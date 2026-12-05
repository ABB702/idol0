"""属性测试：执行轨迹 14 天清理（Property 45 的执行轨迹部分）。

**Validates: Requirements 19.3**

与日志清理共用同一日期规则（``test_p45_log_retention`` 中的 ``is_expired`` / ``in_kept_window``）：
保留含当日在内最近 N 个自然日（本地时区）的轨迹，其余连同步骤一并删除。
"""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime, time, timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

from app.logging_setup import LOG_RETENTION_DAYS
from app.trace import purge_older_than
from tests.integration.db_support import isolated_conn, run_async
from tests.property.test_p45_log_retention import in_kept_window, is_expired

# 限定在 1970 之后，避免 Windows 上 naive→本地时区转换失败
_dates = st.dates(min_value=date(2000, 1, 1), max_value=date(2100, 12, 31))
_times = st.sampled_from([time(0, 0, 0), time(0, 0, 1), time(12, 0), time(23, 59, 59)])


class _ConnPool:
    """把单条（事务内）连接伪装成带 ``connection()`` 的池，样例结束随连接整体回滚。"""

    def __init__(self, conn):
        self._conn = conn

    @asynccontextmanager
    async def connection(self):
        yield self._conn


@st.composite
def _scenario(draw):
    today = draw(_dates)
    days = draw(st.integers(min_value=1, max_value=30))
    offsets = draw(st.lists(st.integers(min_value=-45, max_value=3), min_size=0, max_size=20))
    items = [(today + timedelta(days=o), draw(_times)) for o in offsets]
    return today, days, items


# Feature: knowledge-agent-app, Property 45: 日志与执行轨迹保留
@settings(max_examples=100, deadline=None)
@given(scenario=_scenario())
def test_purge_removes_exactly_traces_outside_window(db_dsn, scenario):
    """被清理的恰为本地日期早于 today−(N−1) 的轨迹；窗口内（含当日及未来）全部保留，步骤随级联删除。"""
    today, days, items = scenario

    async def run():
        async with isolated_conn(db_dsn) as conn:
            expected_alive: set[uuid.UUID] = set()
            expected_dead: set[uuid.UUID] = set()
            for day, t in items:
                created = datetime.combine(day, t).astimezone()
                cur = await conn.execute(
                    "INSERT INTO execution_traces (kind, ref_id, created_at) VALUES ('chat', %s, %s) RETURNING id",
                    (uuid.uuid4(), created),
                )
                trace_id = (await cur.fetchone())[0]
                await conn.execute(
                    "INSERT INTO trace_steps (trace_id, idx, name, started_at, duration_ms, status)"
                    " VALUES (%s, 0, 's', %s, 1, 'success')",
                    (trace_id, created),
                )
                (expected_dead if is_expired(day, today, days) else expected_alive).add(trace_id)
                if not is_expired(day, today, days):
                    assert day > today or in_kept_window(day, today, days)

            deleted = await purge_older_than(_ConnPool(conn), days, today=today)

            cur = await conn.execute("SELECT id FROM execution_traces")
            alive = {r[0] for r in await cur.fetchall()}
            cur = await conn.execute("SELECT DISTINCT trace_id FROM trace_steps")
            with_steps = {r[0] for r in await cur.fetchall()}
            assert deleted == len(expected_dead)
            assert alive == expected_alive
            assert with_steps == expected_alive

    run_async(run())


def test_default_retention_is_14_days():
    assert LOG_RETENTION_DAYS == 14
