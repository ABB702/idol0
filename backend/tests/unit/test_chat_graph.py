"""对话图单元测试（任务 10.25）：假 LLM、假检索管线，不访问数据库。"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from app.agents.answer import AnswerProgress
from app.graphs.chat_graph import ChatDeps, build_chat_graph
from app.retrieval.pipeline import RetrievalResult
from app.retrieval.query_assembly import QueryItem
from app.retrieval.types import ContextParent
from app.settings.schema import Settings
from app.trace import TraceRecorder, trace_config


class FakeLLM:
    def __init__(self, route: str = "simple", router_error: Exception | None = None) -> None:
        self.route, self.router_error = route, router_error
        self.router_calls = 0

    async def complete(self, messages: Any, **kw: Any) -> str:
        self.router_calls += 1
        if self.router_error:
            raise self.router_error
        return '{"route": "%s"}' % self.route

    async def stream_chat(self, messages: Any, **kw: Any):
        for part in ("答案", "见资料[1]"):
            yield part


class FakePipeline:
    def __init__(self, result: RetrievalResult | None = None, delay: float = 0.0, error: Exception | None = None):
        self.result, self.delay, self.error, self.calls = result, delay, error, 0

    async def run(self, query: str, history: Any, config: Any, recorder: Any) -> RetrievalResult:
        self.calls += 1
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        assert self.result is not None
        return self.result


def _parent() -> ContextParent:
    return ContextParent("p1", "d1", "标题", "site", "https://e.com/a", "正文", 1, 0.9, (1,))


def _ok() -> RetrievalResult:
    return RetrievalResult(status="ok", queries=(QueryItem("问", "original"),), parents=(_parent(),))


async def _run(llm: FakeLLM, pipeline: FakePipeline, *, force: bool = False, timeout: float = 30.0):
    async def settings() -> Settings:
        return Settings()

    deps = ChatDeps(llm=llm, pipeline=pipeline, settings_provider=settings, retrieval_timeout=timeout)  # type: ignore[arg-type]
    rec = TraceRecorder(None, "chat", "00000000-0000-0000-0000-000000000001")
    config = trace_config(rec, {"configurable": {"deps": deps, "progress": AnswerProgress()}})
    events: list[dict] = []
    final: dict = {}
    graph = build_chat_graph()
    async for mode, chunk in graph.astream(
        {"query": "问", "history": [], "force_retrieval": force}, config, stream_mode=["custom", "values"]
    ):
        if mode == "custom":
            events.append(chunk)
        else:
            final = chunk
    return final, events, rec


@pytest.mark.asyncio
async def test_simple_route_skips_retrieval() -> None:
    pipeline = FakePipeline(_ok())
    final, events, rec = await _run(FakeLLM("simple"), pipeline)
    assert pipeline.calls == 0
    assert final["retrieval_status"] == "not_run" and final["answer_status"] == "completed"
    assert final["citations"] == []
    assert [e["event"] for e in events][0] == "route"
    assert {s.name: s.status for s in rec.steps}["retrieval_agent"] == "skipped"


@pytest.mark.asyncio
async def test_complex_route_with_citations() -> None:
    final, events, _ = await _run(FakeLLM("complex"), FakePipeline(_ok()))
    assert final["route"] == "complex" and final["route_source"] == "router"
    assert [c.n for c in final["citations"]] == [1]
    assert [e["event"] for e in events if e["event"] != "token"] == ["route", "retrieval"]


@pytest.mark.asyncio
async def test_forced_retrieval_does_not_call_router() -> None:
    llm = FakeLLM("simple")
    final, _, _ = await _run(llm, FakePipeline(_ok()), force=True)
    assert llm.router_calls == 0 and final["route_source"] == "forced" and final["route"] == "complex"


@pytest.mark.asyncio
async def test_router_failure_falls_back_to_retrieval() -> None:
    llm = FakeLLM(router_error=RuntimeError("boom"))
    final, _, _ = await _run(llm, FakePipeline(_ok()))
    assert (final["route"], final["route_source"], final["route_failure"]) == ("complex", "fallback", "failed")


@pytest.mark.asyncio
async def test_retrieval_timeout_marks_failed_and_answers() -> None:
    final, _, rec = await _run(FakeLLM("complex"), FakePipeline(_ok(), delay=1.0), timeout=0.05)
    assert final["retrieval_status"] == "failed" and final["parents"] == []
    assert final["answer"].startswith("本次知识库检索失败。") and final["citations"] == []
    assert {s.name: s.status for s in rec.steps}["retrieval_agent"] == "failed"


@pytest.mark.asyncio
async def test_pipeline_exception_marks_failed() -> None:
    final, _, _ = await _run(FakeLLM("complex"), FakePipeline(error=RuntimeError("x")))
    assert final["retrieval_status"] == "failed"
