"""聊天服务（任务 10.26；需求 3.1、3.6–3.8、3.9、4.7、11.7、17.1、17.10、17.15）。

> 任务文档写的是 ``backend/app/services/chat_service.py``；``app/services.py`` 已是服务容器模块，
> 同名包与模块不能共存，因此聊天服务放在 ``app/chat_service.py``。

编排一次对话请求的 SSE 事件序列。服务产出 ``(event, data)`` 元组的异步迭代器（``None`` 表示 15 秒保活，
API 层写成 ``: ping`` 注释）：

``meta`` → ``route`` → ``retrieval``（仅复杂问题）→ ``token``* → ``citations`` → ``done``；失败时以 ``error`` 结束。

生命周期
========

- 生成在独立的后台任务里运行，事件经队列送出；HTTP 连接断开（迭代器被关闭）视同"停止生成"，已生成的部分被保存。
- ``stop(message_id)``：取消任务并在 2 秒内等待其保存"已中断"的部分内容（需求 3.7）。
- 回复完整且走知识库路径时，在 ``done`` 之后用 ``EvaluationService.start`` 启动后台评测（需求 17.1），
  评测不会阻塞新消息；停止生成或 DeepSeek 调用失败的回复不评测（需求 17.15）。
- 失败：用户消息保留，回复记为 ``failed`` 并带错误类别（鉴权失败、余额不足、超时、限流、网络错误…），
  重试用新回复替换失败回复（需求 3.8、3.9）。
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.agents.answer import AnswerProgress, select_variant
from app.agents.citations import Citation, extract_citations
from app.agents.history import Turn
from app.agents.validation import validate_message
from app.db import chat_repo
from app.db.chat_repo import Message
from app.graphs.chat_graph import ChatDeps, build_chat_graph
from app.llm.errors import LLMError
from app.settings.schema import Settings
from app.trace import TraceRecorder, describe_error, trace_config

logger = logging.getLogger(__name__)

__all__ = ["ApiKeyMissing", "ChatEvent", "ChatService", "KEEPALIVE_SECONDS", "STOP_WAIT_SECONDS"]

KEEPALIVE_SECONDS = 15.0
STOP_WAIT_SECONDS = 2.0  # 需求 3.7

ChatEvent = tuple[str, dict[str, Any]]

OTHER_ERROR = "其他错误"


class ApiKeyMissing(RuntimeError):
    """未配置 DeepSeek API Key（需求 2.10）：接口返回 400，前端提示前往设置页。"""


@dataclass(slots=True)
class _Active:
    task: asyncio.Task[None]
    progress: AnswerProgress
    stopped: bool = False


@dataclass(slots=True)
class _Outcome:
    """一次生成的最终状态，用于落库与事件。"""

    status: str  # completed | interrupted | failed
    state: dict[str, Any] = field(default_factory=dict)
    error: LLMError | None = None
    error_category: str | None = None
    error_message: str | None = None


class ChatService:
    def __init__(
        self,
        pool: Any,
        deps: ChatDeps,
        settings_provider: Callable[[], Awaitable[Settings]],
        *,
        evaluation: Any | None = None,
        keepalive: float = KEEPALIVE_SECONDS,
    ) -> None:
        self._pool = pool
        self._deps = deps
        self._settings_provider = settings_provider
        self._evaluation = evaluation
        self._keepalive = keepalive
        self._graph = build_chat_graph()
        self._active: dict[str, _Active] = {}

    # ------------------------------------------------------------------ 对外

    async def send(
        self, conversation_id: str, content: str, *, force_retrieval: bool = False
    ) -> AsyncIterator[ChatEvent | None]:
        """发送一条消息并流式返回事件。校验失败 / 会话不存在 / 缺少 API Key 在返回迭代器之前抛出。"""
        text = validate_message(content)  # ContentValidationError
        await self._require_api_key()
        async with self._pool.connection() as conn:
            user = await chat_repo.save_message(conn, conversation_id, "user", text)  # ConversationNotFound
            reply = await chat_repo.save_message(conn, conversation_id, "assistant", "", reply_to=user.id)
        return self._stream(user, reply, force_retrieval)

    async def retry(self, failed_reply_id: str) -> AsyncIterator[ChatEvent | None]:
        """重试：用新回复替换失败回复（需求 3.9）。目标不是失败回复时抛出 ``ReplyNotReplaceable``。"""
        await self._require_api_key()
        async with self._pool.connection() as conn:
            old = await chat_repo.get_message(conn, failed_reply_id)
            if old is None or old.reply_to is None:
                raise chat_repo.ReplyNotReplaceable(failed_reply_id, "不是回复消息")
            user = await chat_repo.get_message(conn, old.reply_to)
            if user is None:
                raise chat_repo.ReplyNotReplaceable(failed_reply_id, "找不到所属用户消息")
            reply = await chat_repo.replace_failed_reply(conn, failed_reply_id)
        return self._stream(user, reply, old.route_source == "forced")

    async def stop(self, message_id: str) -> bool:
        """停止生成：2 秒内终止并保存部分内容。没有进行中的生成返回 ``False``。"""
        active = self._active.get(message_id)
        if active is None or active.task.done():
            return False
        active.stopped = True
        active.task.cancel()
        await asyncio.wait({active.task}, timeout=STOP_WAIT_SECONDS)
        return True

    def is_generating(self, message_id: str) -> bool:
        active = self._active.get(message_id)
        return active is not None and not active.task.done()

    async def aclose(self) -> None:
        tasks = [a.task for a in self._active.values() if not a.task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # ------------------------------------------------------------------ 内部

    async def _require_api_key(self) -> None:
        if not (await self._settings_provider()).deepseek.api_key:
            raise ApiKeyMissing("尚未配置 DeepSeek API Key，请先在设置页填写")

    async def _stream(self, user: Message, reply: Message, force: bool) -> AsyncIterator[ChatEvent | None]:
        queue: asyncio.Queue[ChatEvent | None] = asyncio.Queue()
        progress = AnswerProgress()
        task = asyncio.create_task(self._execute(user, reply, force, progress, queue), name=f"chat-{reply.id}")
        self._active[reply.id] = _Active(task, progress)
        try:
            yield (
                "meta",
                {
                    "conversation_id": user.conversation_id,
                    "user_message_id": user.id,
                    "assistant_message_id": reply.id,
                },
            )
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), self._keepalive)
                except TimeoutError:
                    yield None  # 保活
                    continue
                if item is None:
                    return
                yield item
        finally:
            if not task.done():  # 客户端断开：视同停止生成
                self._active[reply.id].stopped = True
                task.cancel()
                await asyncio.wait({task}, timeout=STOP_WAIT_SECONDS)
            self._active.pop(reply.id, None)

    async def _execute(
        self,
        user: Message,
        reply: Message,
        force: bool,
        progress: AnswerProgress,
        queue: asyncio.Queue[ChatEvent | None],
    ) -> None:
        state: dict[str, Any] = {"retrieval_status": "not_run"}
        outcome: _Outcome
        try:
            try:
                history = await self._history(user)
                recorder = TraceRecorder(self._pool, "chat", uuid.UUID(reply.id))
                await recorder.start()
                config = trace_config(recorder, {"configurable": {"deps": self._deps, "progress": progress}})
                initial = {
                    "conversation_id": user.conversation_id,
                    "user_message_id": user.id,
                    "assistant_message_id": reply.id,
                    "query": user.content,
                    "force_retrieval": force,
                    "history": history,
                    "retrieval_status": "not_run",
                }
                async for mode, chunk in self._graph.astream(initial, config, stream_mode=["custom", "values"]):
                    if mode == "custom":
                        if chunk.get("event") in ("token", "route", "retrieval"):
                            queue.put_nowait((chunk["event"], chunk["data"]))
                    else:
                        state = chunk
                outcome = self._outcome_from_state(state, progress)
            except asyncio.CancelledError:
                outcome = _Outcome("interrupted", state)
            except Exception as exc:  # noqa: BLE001 - 图执行的未预期错误
                logger.error("对话生成出现未预期的错误：%s", describe_error(exc))
                outcome = _Outcome("failed", state, error_category=OTHER_ERROR, error_message=describe_error(exc))
            await self._finish(user, reply, state, progress, outcome, queue)
        finally:
            queue.put_nowait(None)

    async def _history(self, user: Message) -> list[Turn]:
        async with self._pool.connection() as conn:
            return await chat_repo.get_history(conn, user.conversation_id, before_seq=user.seq)

    @staticmethod
    def _outcome_from_state(state: dict[str, Any], progress: AnswerProgress) -> _Outcome:
        if state.get("answer_status") == "failed":
            err: LLMError | None = state.get("answer_error")
            return _Outcome(
                "failed",
                state,
                error=err,
                error_category=err.display_category if err is not None else OTHER_ERROR,
                error_message=err.message if err is not None else "回复生成失败",
            )
        return _Outcome("completed", state)

    async def _finish(
        self,
        user: Message,
        reply: Message,
        state: dict[str, Any],
        progress: AnswerProgress,
        outcome: _Outcome,
        queue: asyncio.Queue[ChatEvent | None],
    ) -> None:
        route = state.get("route")
        answer_path = None if route is None else ("direct" if route == "simple" else "kb")
        retrieval_status = state.get("retrieval_status")
        retrieval_db = retrieval_status if retrieval_status in ("ok", "empty", "failed") else None
        content = state.get("answer") if outcome.status == "completed" else progress.text
        content = content or progress.text or ""
        parents = state.get("parents", [])
        citations: list[Citation] = []
        if answer_path == "kb" and outcome.status in ("completed", "interrupted"):
            variant = select_variant(route, retrieval_status or "not_run", parents)  # type: ignore[arg-type]
            if variant == "kb":
                citations = state.get("citations") if outcome.status == "completed" else None  # type: ignore[assignment]
                if citations is None:
                    citations = extract_citations(content, parents)

        try:
            async with self._pool.connection() as conn:
                await chat_repo.finalize_reply(
                    conn,
                    reply.id,
                    content=content,
                    status=outcome.status,
                    answer_path=answer_path,
                    route_source=state.get("route_source"),
                    retrieval_status=retrieval_db,
                    error_category=outcome.error_category,
                    error_message=outcome.error_message,
                )
                if citations:
                    await chat_repo.save_citations(conn, reply.id, citations)
        except Exception as exc:  # noqa: BLE001 - 落库失败：告知前端本次回复失败，用户消息仍保留
            logger.error("保存回复失败：%s", describe_error(exc))
            queue.put_nowait(("error", {"message_id": reply.id, "category": OTHER_ERROR, "message": "保存回复失败"}))
            return

        if outcome.status == "failed":
            queue.put_nowait(
                (
                    "error",
                    {
                        "message_id": reply.id,
                        "category": outcome.error_category,
                        "message": outcome.error_message,
                        "kind": outcome.error.kind.value if outcome.error is not None else "other",
                    },
                )
            )
            return

        if citations:
            queue.put_nowait(("citations", {"message_id": reply.id, "items": [c.to_dict() for c in citations]}))
        queue.put_nowait(
            (
                "done",
                {
                    "message_id": reply.id,
                    "status": outcome.status,
                    "answer_path": answer_path,
                    "route_source": state.get("route_source"),
                    "retrieval_status": retrieval_db,
                },
            )
        )
        if outcome.status == "completed" and answer_path == "kb" and self._evaluation is not None:
            try:
                self._evaluation.start(reply.id, user.content, list(parents), content)
            except Exception as exc:  # noqa: BLE001 - 评测启动失败不影响回复
                logger.error("启动后台评测失败：%s", describe_error(exc))
