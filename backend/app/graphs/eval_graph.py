"""评测图与评测服务（任务 10.23；需求 17.1、17.9–17.11、17.13–17.15、18.3、18.4、18.7、19.5）。

评测图::

    build_prompt → call_llm →（通过 → save；失败且已请求不足 3 次 → call_llm；
                                 3 次均失败或致命错误 → mark_failed）

``call_llm`` 节点内完成"请求 + 解析校验"（见 :meth:`app.agents.evaluator.Evaluator.request_once`），
每次请求的原始输出与失败类别追加到 ``attempts``；最终失败时随评测记录持久化（需求 18.4）。
评测上下文独立于 Answer_Agent：只发送一条 user 消息，不带系统提示词与会话历史。

:class:`EvaluationService` 负责记录的创建 / 完成 / 失败、``eval_status`` 事件发布与后台任务管理：

- ``start``：创建后台任务（同一条回复已有评测在进行时忽略），不阻塞调用方；
- ``run``：执行一次评测并等待结束，不抛出业务异常（只有取消会向外传播）；
- ``evaluate_message``：手动评测 / 重新评测——沿用已有记录的评测输入；没有记录时以回复所在会话的
  前一条用户消息为问题，知识库路径用引用快照作为检索上下文，直接回答路径用空上下文（需求 17.11、18.7）。

``eval_status`` 事件载荷：``{"message_id", "status": "running|completed|failed", "result"?, "attempts"?}``，
``result`` 的分数为两位小数的字符串，理由为原文。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.eval_parse import EvaluationResult
from app.agents.evaluator import (
    Evaluator,
    EvalInput,
    RequestOutcome,
    build_request,
    should_retry,
)
from app.agents.eval_prompt import format_retrieved_context
from app.db import chat_repo, eval_repo
from app.db.eval_repo import EvalAttempt, EvaluationRecord
from app.events import EventBus
from app.retrieval.types import ContextParent
from app.trace import describe_error

logger = logging.getLogger(__name__)

__all__ = [
    "EVENT_EVAL_STATUS",
    "EvalState",
    "EvaluationService",
    "build_eval_graph",
    "result_payload",
]

EVENT_EVAL_STATUS = "eval_status"

SaveFn = Callable[[str, EvaluationResult, list[EvalAttempt]], Awaitable[None]]
FailFn = Callable[[str, list[EvalAttempt]], Awaitable[None]]


class EvalState(TypedDict, total=False):
    message_id: str
    query: str
    retrieved_context: str
    ground_truth: str
    llm_answer: str
    messages: list[dict[str, str]]
    attempts: list[EvalAttempt]
    last: RequestOutcome
    result: EvaluationResult
    status: str  # completed | failed


def build_eval_graph(evaluator: Evaluator, save: SaveFn, fail: FailFn) -> Any:
    """装配并编译评测图。``save`` / ``fail`` 由服务注入（落库）。"""

    async def build_prompt(state: EvalState) -> EvalState:
        data = EvalInput(
            query=state["query"],
            retrieved_context=state.get("retrieved_context", ""),
            ground_truth=state.get("ground_truth", ""),
            llm_answer=state["llm_answer"],
        )
        return {"messages": build_request(data), "attempts": []}

    async def call_llm(state: EvalState) -> EvalState:
        outcome = await evaluator.request_once(state["messages"], state.get("retrieved_context", ""))
        attempts = [*state.get("attempts", []), outcome.attempt]
        update: EvalState = {"attempts": attempts, "last": outcome}
        if outcome.result is not None:
            update["result"] = outcome.result
        return update

    def after_call(state: EvalState) -> str:
        last = state["last"]
        if last.ok:
            return "save"
        if should_retry(state["attempts"], last):
            return "call_llm"
        return "mark_failed"

    async def save_node(state: EvalState) -> EvalState:
        await save(state["message_id"], state["result"], state["attempts"])
        return {"status": "completed"}

    async def mark_failed(state: EvalState) -> EvalState:
        await fail(state["message_id"], state["attempts"])
        return {"status": "failed"}

    graph = StateGraph(EvalState)
    graph.add_node("build_prompt", build_prompt)
    graph.add_node("call_llm", call_llm)
    graph.add_node("save", save_node)
    graph.add_node("mark_failed", mark_failed)
    graph.add_edge(START, "build_prompt")
    graph.add_edge("build_prompt", "call_llm")
    graph.add_conditional_edges(
        "call_llm", after_call, {"save": "save", "call_llm": "call_llm", "mark_failed": "mark_failed"}
    )
    graph.add_edge("save", END)
    graph.add_edge("mark_failed", END)
    return graph.compile()


def result_payload(result: EvaluationResult) -> dict[str, str]:
    """事件 / API 载荷：分数为两位小数的字符串，理由为原文。"""
    out: dict[str, str] = {}
    for key, value in result.to_dict().items():
        out[key] = f"{value:.2f}" if not isinstance(value, str) else value
    return out


class EvaluationService:
    """评测服务：落库 + 事件 + 后台任务。"""

    def __init__(self, pool: Any, evaluator: Evaluator, bus: EventBus) -> None:
        self._pool = pool
        self._bus = bus
        self._graph = build_eval_graph(evaluator, self._save, self._fail)
        self._tasks: dict[str, asyncio.Task[None]] = {}

    # ---- 落库 ----
    async def _save(self, message_id: str, result: EvaluationResult, attempts: list[EvalAttempt]) -> None:
        async with self._pool.connection() as conn:
            await eval_repo.complete_evaluation(conn, message_id, result, attempts)
        self._publish(message_id, "completed", result=result_payload(result))

    async def _fail(self, message_id: str, attempts: list[EvalAttempt]) -> None:
        async with self._pool.connection() as conn:
            await eval_repo.fail_evaluation(conn, message_id, attempts)
        self._publish(
            message_id,
            "failed",
            attempts=[{"failure_category": a.failure_category} for a in attempts],
        )

    def _publish(self, message_id: str, status: str, **extra: Any) -> None:
        self._bus.publish(EVENT_EVAL_STATUS, {"message_id": message_id, "status": status, **extra})

    # ---- 执行 ----
    def is_running(self, message_id: str) -> bool:
        task = self._tasks.get(message_id)
        return task is not None and not task.done()

    async def run(
        self,
        message_id: str,
        query: str,
        retrieved_context: str,
        llm_answer: str,
        ground_truth: str = "",
    ) -> EvaluationRecord | None:
        """创建记录（或重置为 running）→ 运行评测图。返回最终记录；创建记录失败返回 ``None``。"""
        try:
            async with self._pool.connection() as conn:
                await eval_repo.create_evaluation(conn, message_id, query, retrieved_context, ground_truth)
        except Exception as exc:  # noqa: BLE001 - 回复已完整展示，评测创建失败只记日志
            logger.error("创建评测记录失败（消息 %s）：%s", message_id, describe_error(exc))
            return None
        self._publish(message_id, "running")
        try:
            await self._graph.ainvoke(
                {
                    "message_id": message_id,
                    "query": query,
                    "retrieved_context": retrieved_context,
                    "ground_truth": ground_truth,
                    "llm_answer": llm_answer,
                }
            )
        except asyncio.CancelledError:
            await self._mark_interrupted(message_id)
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("评测图执行失败（消息 %s）：%s", message_id, describe_error(exc))
            await self._mark_interrupted(message_id)
        try:
            async with self._pool.connection() as conn:
                return await eval_repo.get_evaluation(conn, message_id)
        except Exception:  # noqa: BLE001
            return None

    async def _mark_interrupted(self, message_id: str) -> None:
        """图异常 / 被取消且记录仍为 running 时置为 failed，避免界面永远显示"评测中"。"""
        try:
            async with self._pool.connection() as conn:
                current = await eval_repo.get_evaluation(conn, message_id)
                if current is not None and current.status == "running":
                    await eval_repo.fail_evaluation(conn, message_id, current.attempts and list(current.attempts) or [])
            self._publish(message_id, "failed", attempts=[])
        except Exception as exc:  # noqa: BLE001
            logger.error("标记评测失败时出错（消息 %s）：%s", message_id, describe_error(exc))

    def start(
        self,
        message_id: str,
        query: str,
        parents: list[ContextParent] | None,
        llm_answer: str,
        ground_truth: str = "",
    ) -> asyncio.Task[None] | None:
        """在后台启动评测（对话 ``done`` 之后调用，用户可继续发送新消息）。已有评测进行中则忽略。"""
        return self._spawn(message_id, query, format_retrieved_context(parents), llm_answer, ground_truth)

    def _spawn(
        self, message_id: str, query: str, context: str, llm_answer: str, ground_truth: str
    ) -> asyncio.Task[None] | None:
        if self.is_running(message_id):
            return None

        async def job() -> None:
            await self.run(message_id, query, context, llm_answer, ground_truth)

        task = asyncio.create_task(job(), name=f"eval-{message_id}")
        self._tasks[message_id] = task
        task.add_done_callback(lambda t, mid=message_id: self._tasks.pop(mid, None) if self._tasks.get(mid) is t else None)
        return task

    async def evaluate_message(self, message_id: str) -> str:
        """手动评测 / 重新评测，返回 ``started`` / ``already_running`` / ``not_found`` / ``not_replyable``。

        回复内容不完整（非 completed）时不评测。
        """
        if self.is_running(message_id):
            return "already_running"
        async with self._pool.connection() as conn:
            message = await chat_repo.get_message(conn, message_id)
            if message is None:
                return "not_found"
            if message.role != "assistant" or message.status != "completed":
                return "not_replyable"
            existing = await eval_repo.get_evaluation(conn, message_id)
            if existing is not None:
                query, context, truth = existing.query_text, existing.context_text, existing.ground_truth
            else:
                history = await chat_repo.list_messages(conn, message.conversation_id)
                query = next(
                    (m.content for m in reversed(history) if m.role == "user" and m.seq < message.seq), ""
                )
                context = ""
                truth = ""
                if message.answer_path == "kb":
                    cites = await chat_repo.get_citations(conn, message_id)
                    context = "\n\n".join(f"[{c.n}] {c.title}｜{c.site}｜{c.url}\n{c.content}" for c in cites)
        self._spawn(message_id, query, context, message.content, truth)
        return "started"

    async def aclose(self) -> None:
        tasks = [t for t in self._tasks.values() if not t.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
