"""update_repo 与 UpdateScheduler 的集成测试（真实数据库，需求 13.3、13.5、13.8）。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import psycopg
import pytest
import pytest_asyncio

from app.db import update_repo
from app.db.update_repo import (
    DailyRunAlreadyCompleted,
    RunAlreadyRunning,
    RunNotRunning,
)
from app.update.scheduler import ManualRejection, ManualTriggerRejected, UpdateScheduler
from tests.integration.db_support import rollback_scope



@pytest_asyncio.fixture
async def conn(db_conn: psycopg.AsyncConnection):
    """仓储函数内部用 conn.transaction()：空闲连接上它会真正提交，所以整个样例包在必回滚的作用域里。"""
    async with rollback_scope(db_conn):
        yield db_conn


D1 = date(2025, 3, 10)
D2 = date(2025, 3, 11)
TZ = timezone(timedelta(hours=8))


async def test_create_finish_and_query(conn: psycopg.AsyncConnection) -> None:
    run = await update_repo.create_run(conn, "daily", "startup", D1)
    assert run.status == "running" and run.ended_at is None
    assert (await update_repo.get_running_run(conn)).id == run.id
    assert await update_repo.get_running_run(conn, "initial") is None

    run = await update_repo.update_progress(conn, run.id, {"topic": "ai", "n": 1})
    run = await update_repo.update_progress(conn, run.id, {"n": 2})
    assert dict(run.progress) == {"topic": "ai", "n": 2}

    done = await update_repo.finish_run(conn, run.id, "partial")
    assert done.status == "partial" and done.ended_at is not None
    assert (await update_repo.get_daily_done_run(conn, D1)).id == run.id
    assert await update_repo.get_daily_done_run(conn, D2) is None
    with pytest.raises(RunNotRunning):
        await update_repo.finish_run(conn, run.id, "success")
    with pytest.raises(RunNotRunning):
        await update_repo.update_progress(conn, run.id, {"x": 1})


async def test_only_one_running_and_one_done_per_day(conn: psycopg.AsyncConnection) -> None:
    first = await update_repo.create_run(conn, "daily", "manual", D1)
    with pytest.raises(RunAlreadyRunning):
        await update_repo.create_run(conn, "initial", "startup", D1)
    await update_repo.finish_run(conn, first.id, "failed", failure_reason="LLM 不可用")
    assert (await update_repo.get_run(conn, first.id)).failure_reason == "LLM 不可用"

    second = await update_repo.create_run(conn, "daily", "manual", D1)
    with pytest.raises(ValueError):  # failed 必须给出原因
        await update_repo.finish_run(conn, second.id, "failed")
    await update_repo.finish_run(conn, second.id, "success")
    third = await update_repo.create_run(conn, "daily", "manual", D1)
    await update_repo.finish_run(conn, third.id, "failed", failure_reason="x")
    # 同日第二条成功会被部分唯一索引拒绝
    third_ok = await update_repo.create_run(conn, "daily", "manual", D1)
    with pytest.raises(DailyRunAlreadyCompleted):
        await update_repo.finish_run(conn, third_ok.id, "partial")
    await update_repo.finish_run(conn, third_ok.id, "interrupted")


async def test_interrupt_stale_daily_only(conn: psycopg.AsyncConnection) -> None:
    initial = await update_repo.create_run(conn, "initial", "startup", D1)
    assert await update_repo.interrupt_stale_daily_runs(conn) == []
    assert (await update_repo.get_run(conn, initial.id)).status == "running"
    await update_repo.finish_run(conn, initial.id, "success")

    daily = await update_repo.create_run(conn, "daily", "startup", D1)
    interrupted = await update_repo.interrupt_stale_daily_runs(conn)
    assert [r.id for r in interrupted] == [daily.id]
    assert interrupted[0].status == "interrupted" and interrupted[0].ended_at is not None
    assert await update_repo.get_daily_done_run(conn, D1) is None


async def test_scheduler_tick_and_manual(conn: psycopg.AsyncConnection) -> None:
    now = datetime(2025, 3, 10, 10, 0, tzinfo=TZ)
    ready = {"v": True}
    launched: list[str] = []

    class _Conn:
        async def __aenter__(self):
            return conn

        async def __aexit__(self, *exc):
            return False

    async def run_daily(run):
        launched.append(run.id)
        await update_repo.finish_run(conn, run.id, "success")

    sched = UpdateScheduler(
        _Conn,
        embedding_ready=lambda: ready["v"],
        run_daily=run_daily,
        schedule_time=lambda: time(9, 0),
        clock=lambda: now,
    )
    sched.request_startup_check()

    # 首次构建未完成：清除标志，不触发
    d = await sched.tick()
    assert d.trigger is None and not sched.startup_check_pending
    with pytest.raises(ManualTriggerRejected) as exc:
        await sched.trigger_manual()
    assert exc.value.code is ManualRejection.INITIAL_NOT_DONE

    # 首次构建完成但嵌入模型未就绪：手动被拒绝
    init = await update_repo.create_run(conn, "initial", "startup", D1)
    await update_repo.finish_run(conn, init.id, "success")
    await conn.execute("INSERT INTO build_completion (id, run_id, completed_at) VALUES (1, %s::uuid, now())", (init.id,))
    ready["v"] = False
    with pytest.raises(ManualTriggerRejected) as exc:
        await sched.trigger_manual()
    assert exc.value.code is ManualRejection.EMBEDDING_NOT_READY

    # 就绪后手动触发成功，回调把记录流转为成功；再次手动 → already_done_today（带完成时间）
    ready["v"] = True
    run = await sched.trigger_manual()
    assert run.trigger == "manual" and run.run_date == D1
    await sched._run_task
    assert launched == [run.id]
    with pytest.raises(ManualTriggerRejected) as exc:
        await sched.trigger_manual()
    assert exc.value.code is ManualRejection.ALREADY_DONE_TODAY and exc.value.completed_at is not None


async def test_scheduler_marks_run_failed_when_runner_raises_and_does_not_retry(
    conn: psycopg.AsyncConnection,
) -> None:
    now = datetime(2025, 3, 10, 10, 0, tzinfo=TZ)
    init = await update_repo.create_run(conn, "initial", "startup", D1)
    await update_repo.finish_run(conn, init.id, "success")
    await conn.execute(
        "INSERT INTO build_completion (id, run_id, completed_at) VALUES (1, %s::uuid, now())", (init.id,)
    )

    class _Conn:
        async def __aenter__(self):
            return conn

        async def __aexit__(self, *exc):
            return False

    async def boom(run):
        raise RuntimeError("PostgreSQL 不可访问")

    sched = UpdateScheduler(_Conn, embedding_ready=lambda: True, run_daily=boom, clock=lambda: now)
    sched.request_startup_check()
    decision = await sched.tick()
    assert decision.trigger is not None
    await sched._run_task
    failed = (await update_repo.list_runs(conn, kind="daily", run_date=D1))[0]
    assert failed.status == "failed" and "PostgreSQL 不可访问" in (failed.failure_reason or "")

    # 当日失败后不自动重试：标志已清除，再 tick 不触发；手动仍可重新触发
    assert (await sched.tick()).trigger is None
    assert (await sched.trigger_manual()).trigger == "manual"
    await sched._run_task
