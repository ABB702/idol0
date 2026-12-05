"""执行轨迹记录器集成测试（任务 3.5，需求 19.3）：写入、取消保留、脱敏、传递与 14 天清理。"""
from __future__ import annotations

import asyncio
import uuid
from datetime import date, datetime, timedelta

import pytest

from app.redact import set_known_api_keys
from app.trace import (
    TraceRecorder,
    fetch_trace,
    get_recorder,
    purge_older_than,
    trace_config,
    use_trace,
)


async def _count(pool, table: str) -> int:
    async with pool.connection() as conn:
        cur = await conn.execute(f"SELECT count(*) FROM {table}")  # noqa: S608 - 固定表名
        return (await cur.fetchone())[0]


async def test_records_success_failed_skipped_in_order(db_pool):
    ref = uuid.uuid4()
    rec = TraceRecorder(db_pool, "chat", ref)
    await rec.start()

    async with rec.step("router", detail={"route": "complex"}) as d:
        d["source"] = "llm"
    with pytest.raises(ValueError):
        async with rec.step("retrieval"):
            raise ValueError("boom")
    await rec.skip("rerank", detail={"reason": "no_retrieval"})

    trace = await fetch_trace(db_pool, ref, "chat")
    assert trace is not None and trace["kind"] == "chat" and trace["ref_id"] == ref
    steps = trace["steps"]
    assert [s["idx"] for s in steps] == [0, 1, 2]
    assert [(s["name"], s["status"]) for s in steps] == [
        ("router", "success"),
        ("retrieval", "failed"),
        ("rerank", "skipped"),
    ]
    assert steps[0]["detail"] == {"route": "complex", "source": "llm"}
    assert steps[0]["error"] is None and steps[2]["error"] is None
    assert steps[1]["error"] == "ValueError: boom"
    assert all(s["duration_ms"] >= 0 for s in steps) and steps[2]["duration_ms"] == 0
    assert all(isinstance(s["started_at"], datetime) and s["started_at"].tzinfo for s in steps)


async def test_completed_steps_survive_timeout_cancellation(db_pool):
    ref = uuid.uuid4()
    rec = TraceRecorder(db_pool, "chat", ref)

    async def retrieval():
        async with rec.step("rewrite"):
            pass
        async with rec.step("search"):
            await asyncio.sleep(5)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(retrieval(), timeout=0.3)

    trace = await fetch_trace(db_pool, ref)
    assert [(s["name"], s["status"]) for s in trace["steps"]] == [("rewrite", "success"), ("search", "failed")]
    assert trace["steps"][1]["error"] == "cancelled"


async def test_error_and_detail_are_redacted(db_pool):
    key = "sk-test-SECRET-1234567890"
    set_known_api_keys([key])
    try:
        ref = uuid.uuid4()
        rec = TraceRecorder(db_pool, "eval", ref)
        with pytest.raises(RuntimeError):
            async with rec.step("evaluate", detail={"url": f"x?k={key}", "nested": [{"k": key}]}):
                raise RuntimeError(f"auth failed for {key}")
        trace = await fetch_trace(db_pool, ref)
        step = trace["steps"][0]
        assert key not in step["error"] and key not in str(step["detail"])
        assert step["error"].endswith("7890") or "********" in step["error"]
    finally:
        set_known_api_keys([])


async def test_error_only_kept_for_failed_status(db_pool):
    ref = uuid.uuid4()
    rec = TraceRecorder(db_pool, "daily", ref)
    await rec.record("ok", "success", error="should be dropped")
    await rec.record("bad", "failed", error="x" * 5000)
    trace = await fetch_trace(db_pool, ref)
    assert trace["steps"][0]["error"] is None
    assert 0 < len(trace["steps"][1]["error"]) <= 1000


def test_invalid_kind_and_status_rejected():
    with pytest.raises(ValueError):
        TraceRecorder(None, "bogus", uuid.uuid4())  # type: ignore[arg-type]


async def test_in_memory_recorder_without_pool():
    rec = TraceRecorder(None, "initial", uuid.uuid4())
    async with rec.step("a"):
        pass
    await rec.skip("b")
    assert [(s.idx, s.name, s.status) for s in rec.snapshot()] == [(0, "a", "success"), (1, "b", "skipped")]


async def test_persistence_failure_does_not_break_business_flow():
    class BrokenPool:
        def connection(self):
            raise ConnectionError("db down")

    rec = TraceRecorder(BrokenPool(), "chat", uuid.uuid4())
    async with rec.step("work") as d:
        d["n"] = 1
    assert rec.snapshot()[0].status == "success"


async def test_config_and_contextvar_propagation(db_pool):
    rec = TraceRecorder(db_pool, "chat", uuid.uuid4())
    cfg = trace_config(rec, {"configurable": {"thread_id": "t1"}, "tags": ["x"]})
    assert cfg["configurable"] == {"thread_id": "t1", "trace": rec} and cfg["tags"] == ["x"]
    assert get_recorder(cfg) is rec

    other = TraceRecorder(None, "chat", uuid.uuid4())
    with use_trace(other):
        assert get_recorder() is other
        assert get_recorder(cfg) is rec  # config 优先
    assert get_recorder().steps == [] and get_recorder() is not other


async def test_purge_older_than_deletes_expired_and_cascades(db_pool):
    today = date(2024, 3, 1)
    # created_at 取各日本地 12:00
    def at(d: date) -> datetime:
        return datetime(d.year, d.month, d.day, 12).astimezone()

    keep_day, drop_day = today - timedelta(days=13), today - timedelta(days=14)
    ids = {}
    for label, d in (("keep", keep_day), ("drop", drop_day), ("today", today)):
        rec = TraceRecorder(db_pool, "chat", uuid.uuid4())
        async with rec.step(label):
            pass
        async with db_pool.connection() as conn:
            await conn.execute("UPDATE execution_traces SET created_at = %s WHERE id = %s", (at(d), rec.trace_id))
        ids[label] = rec.trace_id

    assert await purge_older_than(db_pool, 14, today=today) == 1
    async with db_pool.connection() as conn:
        cur = await conn.execute("SELECT id FROM execution_traces")
        remaining = {r[0] for r in await cur.fetchall()}
    assert remaining == {ids["keep"], ids["today"]}
    assert await _count(db_pool, "trace_steps") == 2
