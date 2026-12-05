"""聊天服务集成测试（任务 10.26；真实测试库，假 LLM / 假检索管线）。"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

import pytest

from app.chat_service import ApiKeyMissing, ChatService
from app.db import chat_repo
from app.graphs.chat_graph import ChatDeps
from app.llm.errors import LLMError, LLMErrorKind
from app.retrieval.pipeline import RetrievalResult
from app.retrieval.query_assembly import QueryItem
from app.retrieval.types import ContextParent
from app.settings.schema import DeepSeekSettings, Settings


class FakeLLM:
    def __init__(self, route: str = "complex", parts: tuple[str, ...] = ("答案", "见资料[1]"), fail: bool = False,
                 slow: bool = False) -> None:
        self.route, self.parts, self.fail, self.slow = route, parts, fail, slow

    async def complete(self, messages: Any, **kw: Any) -> str:
        return '{"route": "%s"}' % self.route

    async def stream_chat(self, messages: Any, **kw: Any):
        for part in self.parts:
            yield part
            if self.slow:
                await asyncio.sleep(5)
        if self.fail:
            raise LLMError(LLMErrorKind.AUTH, "bad key")


class FakePipeline:
    async def run(self, query: str, history: Any, config: Any, recorder: Any) -> RetrievalResult:
        parent = ContextParent("11111111-1111-1111-1111-111111111111", "d", "标题", "site", "https://e.com/a",
                               "资料正文", 1, 0.9, (1,))
        return RetrievalResult(status="ok", queries=(QueryItem(query, "original"),), parents=(parent,))


class FakeEvaluation:
    def __init__(self) -> None:
        self.started: list[str] = []

    def start(self, message_id: str, *args: Any) -> None:
        self.started.append(message_id)


def _service(pool, llm, evaluation=None, api_key: str = "sk-test") -> ChatService:
    async def settings() -> Settings:
        return replace(Settings(), deepseek=DeepSeekSettings(api_key=api_key))

    deps = ChatDeps(llm=llm, pipeline=FakePipeline(), settings_provider=settings)  # type: ignore[arg-type]
    return ChatService(pool, deps, settings, evaluation=evaluation, keepalive=0.5)


async def _conversation(pool) -> str:
    async with pool.connection() as conn:
        return (await chat_repo.create_conversation(conn, "测试")).id


async def _collect(stream) -> list[tuple[str, dict]]:
    return [item async for item in stream if item is not None]


@pytest.mark.asyncio
async def test_complete_kb_reply_with_citation_and_eval(db_pool) -> None:
    ev = FakeEvaluation()
    service = _service(db_pool, FakeLLM(), ev)
    conv = await _conversation(db_pool)
    events = await _collect(await service.send(conv, "  怎么用？  "))
    names = [e for e, _ in events]
    assert names[0] == "meta" and names[1] == "route" and "retrieval" in names
    assert names[-2:] == ["citations", "done"]
    reply_id = events[0][1]["assistant_message_id"]
    assert events[-1][1]["answer_path"] == "kb" and events[-1][1]["status"] == "completed"
    async with db_pool.connection() as conn:
        msgs = await chat_repo.list_messages(conn, conv)
        cites = await chat_repo.get_citations(conn, reply_id)
    assert [m.role for m in msgs] == ["user", "assistant"] and msgs[0].content == "怎么用？"
    assert msgs[1].status == "completed" and msgs[1].content == "答案见资料[1]" and msgs[1].retrieval_status == "ok"
    assert [c.n for c in cites] == [1]
    assert ev.started == [reply_id]


@pytest.mark.asyncio
async def test_direct_reply_not_evaluated(db_pool) -> None:
    ev = FakeEvaluation()
    service = _service(db_pool, FakeLLM("simple", parts=("你好",)), ev)
    conv = await _conversation(db_pool)
    events = await _collect(await service.send(conv, "你好"))
    assert events[-1][0] == "done" and events[-1][1]["answer_path"] == "direct"
    assert "citations" not in [e for e, _ in events] and ev.started == []


@pytest.mark.asyncio
async def test_missing_api_key_and_invalid_message(db_pool) -> None:
    conv = await _conversation(db_pool)
    with pytest.raises(ApiKeyMissing):
        await _service(db_pool, FakeLLM(), api_key="").send(conv, "问题")
    with pytest.raises(Exception):  # 空消息
        await _service(db_pool, FakeLLM()).send(conv, "   ")


@pytest.mark.asyncio
async def test_llm_failure_then_retry_replaces_reply(db_pool) -> None:
    ev = FakeEvaluation()
    conv = await _conversation(db_pool)
    events = await _collect(await _service(db_pool, FakeLLM(fail=True), ev).send(conv, "问题"))
    assert events[-1][0] == "error" and events[-1][1]["category"] == "鉴权失败"
    failed_id = events[0][1]["assistant_message_id"]
    assert ev.started == []  # 失败的回复不评测
    async with db_pool.connection() as conn:
        assert [m.status for m in await chat_repo.list_messages(conn, conv)] == [None, "failed"]

    events = await _collect(await _service(db_pool, FakeLLM(), ev).retry(failed_id))
    assert events[-1][0] == "done"
    async with db_pool.connection() as conn:
        msgs = await chat_repo.list_messages(conn, conv)
    assert [m.role for m in msgs] == ["user", "assistant"] and msgs[1].status == "completed"
    assert msgs[1].id != failed_id


@pytest.mark.asyncio
async def test_stop_generation_saves_partial_as_interrupted(db_pool) -> None:
    ev = FakeEvaluation()
    service = _service(db_pool, FakeLLM(slow=True), ev)
    conv = await _conversation(db_pool)
    stream = await service.send(conv, "问题")
    seen: list[tuple[str, dict]] = []
    reply_id = ""
    async for item in stream:
        if item is None:
            continue
        seen.append(item)
        if item[0] == "meta":
            reply_id = item[1]["assistant_message_id"]
        if item[0] == "token":
            assert await service.stop(reply_id) is True
    assert seen[-1][0] == "done" and seen[-1][1]["status"] == "interrupted"
    async with db_pool.connection() as conn:
        reply = (await chat_repo.list_messages(conn, conv))[1]
    assert reply.status == "interrupted" and reply.content == "答案"
    assert ev.started == []  # 未完整生成，不自动评测
    assert await service.stop(reply_id) is False
