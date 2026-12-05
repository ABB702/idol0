"""丢弃台账（app.update.discard）的集成测试。

**Validates: Requirements 12.5, 12.7, 14.10, 14.12, 16.4, 19.2, 22.12**
"""
from __future__ import annotations

from datetime import date

import psycopg
import pytest

from app.crawl.adapters.base import CrawlMode, FetchError, FetchErrorKind
from app.update.discard import (
    DiscardLedger,
    FailureStep,
    count_robots_denied,
    fetch_category_counts,
    list_discards,
)

DAY = date(2025, 1, 2)


async def _run(conn: psycopg.AsyncConnection, kind: str = "daily") -> str:
    cur = await conn.execute(
        "INSERT INTO update_runs (kind, trigger, run_date, status)"
        " VALUES (%s, 'manual', %s, 'running') RETURNING id::text",
        (kind, DAY),
    )
    return (await cur.fetchone())[0]


async def test_step_failures_map_to_categories_and_count_once(db_conn: psycopg.AsyncConnection) -> None:
    run_id = await _run(db_conn)
    ledger = DiscardLedger(db_conn, run_id, DAY, CrawlMode.DAILY_UPDATE)

    steps = [
        ("https://a.com/1", FailureStep.FETCH, "抓取失败"),
        ("https://a.com/2", FailureStep.CLEAN, "解析失败"),
        ("https://a.com/3", FailureStep.CLASSIFY, "过滤失败"),
        ("https://a.com/4", FailureStep.EMBED, "入库失败"),
    ]
    for url, step, expected in steps:
        res = await ledger.record_step_failure(url, step, "原因")
        assert (res.category, res.counted) == (expected, True)

    # 同一 URL 再次出现（即使类别不同）不计入
    again = await ledger.record("https://a.com/1", "重复", "再次出现")
    assert again.counted is False and again.duplicate is True

    counts = await ledger.counts()
    assert sum(counts.values()) == 4
    assert [r.category for r in await list_discards(db_conn, run_id)] == [s[2] for s in steps]


async def test_processed_url_is_not_counted_later(db_conn: psycopg.AsyncConnection) -> None:
    run_id = await _run(db_conn)
    ledger = DiscardLedger(db_conn, run_id, DAY, CrawlMode.DAILY_UPDATE)
    assert ledger.mark_processed("https://a.com/ok") is True
    res = await ledger.record("https://a.com/ok", "重复", "同任务重复")
    assert res.counted is False and res.duplicate is True
    assert sum((await ledger.counts()).values()) == 0


async def test_robots_denied_daily_is_fetch_failure(db_conn: psycopg.AsyncConnection) -> None:
    run_id = await _run(db_conn)
    ledger = DiscardLedger(db_conn, run_id, DAY, CrawlMode.DAILY_UPDATE)
    err = FetchError(FetchErrorKind.ROBOTS_DENIED, "https://a.com/x")
    res = await ledger.record_fetch_error("https://a.com/x", err)
    assert (res.category, res.counted) == ("抓取失败", True)
    (rec,) = await list_discards(db_conn, run_id)
    assert rec.reason.startswith("robots 禁止")
    assert ledger.robots_denied == ()


async def test_robots_denied_initial_not_in_discard_records(db_conn: psycopg.AsyncConnection) -> None:
    run_id = await _run(db_conn, "initial")
    ledger = DiscardLedger(db_conn, run_id, DAY, CrawlMode.INITIAL_BUILD)
    robots = FetchError(FetchErrorKind.ROBOTS_DENIED, "https://a.com/x")
    res = await ledger.record_fetch_error("https://a.com/x", robots)
    assert (res.category, res.counted) == ("robots 禁止", False)
    # 重复出现不再记录
    assert (await ledger.record_fetch_error("https://a.com/x", robots)).duplicate is True
    # 其他抓取错误仍计入 "抓取失败"
    other = FetchError(FetchErrorKind.TIMEOUT, "https://a.com/y")
    assert (await ledger.record_fetch_error("https://a.com/y", other)).counted is True

    assert ledger.robots_denied == ("https://a.com/x",)
    counts = await ledger.counts()
    assert counts["抓取失败"] == 1 and sum(counts.values()) == 1

    # 报告层：从 crawl_queue 读取 robots 禁止数量
    await db_conn.execute(
        "INSERT INTO crawl_queue (run_id, site_key, url, depth, status, error)"
        " VALUES (%s::uuid, 's', 'https://a.com/x', 0, 'discarded', 'robots 禁止')",
        (run_id,),
    )
    assert await count_robots_denied(db_conn, run_id) == 1


async def test_rejects_non_discard_category(db_conn: psycopg.AsyncConnection) -> None:
    run_id = await _run(db_conn)
    ledger = DiscardLedger(db_conn, run_id, DAY, CrawlMode.DAILY_UPDATE)
    with pytest.raises(ValueError):
        await ledger.record("https://a.com/z", "robots 禁止", "x")


async def test_open_resumes_and_date_aggregation(db_conn: psycopg.AsyncConnection) -> None:
    run1, run2 = await _run(db_conn), None
    await db_conn.execute("UPDATE update_runs SET status = 'failed' WHERE id = %s::uuid", (run1,))
    run2 = await _run(db_conn)

    first = DiscardLedger(db_conn, run1, DAY, CrawlMode.DAILY_UPDATE)
    await first.record("https://a.com/1", "非主题", "无关", topic=None)
    resumed = await DiscardLedger.open(db_conn, run1, DAY, CrawlMode.DAILY_UPDATE)
    assert (await resumed.record("https://a.com/1", "重复", "x")).duplicate is True

    await DiscardLedger(db_conn, run2, DAY, CrawlMode.DAILY_UPDATE).record("https://a.com/1", "非主题", "无关")
    by_date = await fetch_category_counts(db_conn, run_date=DAY)
    assert by_date["非主题"] == 2 and sum(by_date.values()) == 2
    assert (await fetch_category_counts(db_conn, run_ids=[run1]))["非主题"] == 1
