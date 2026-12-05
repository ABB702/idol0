"""日报聚合、渲染与仓储（app.update.report）的集成测试。

**Validates: Requirements 16.1, 16.2, 16.3, 16.4, 16.7, 16.8, 16.10, 12.9**
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import psycopg
import pytest

from app.content.chunk_types import ChildChunkPlan, ChunkPlan, ParentChunkPlan
from app.crawl.adapters.base import CrawlMode
from app.db.kb_repo import INITIAL_BATCH, NewDocument, ingest_document
from app.update.discard import DISCARD_CATEGORIES, DiscardLedger
from app.update.report import (
    NO_NEW_KNOWLEDGE,
    NO_NEW_TOPIC,
    KeyPoint,
    Report,
    apply_summaries,
    build_initial_report,
    build_report,
    count_unviewed,
    get_report,
    list_reports,
    mark_viewed,
    render_report_markdown,
    save_report,
    update_report_content,
)
from tests.integration.db_support import rollback_scope

DAY = date(2025, 1, 2)
T0 = datetime(2025, 1, 2, 8, 0, tzinfo=timezone.utc)
END = datetime(2025, 1, 2, 9, 0, tzinfo=timezone.utc)


def _vec(i: int = 0) -> list[float]:
    v = [0.0] * 1024
    v[i % 1024] = 1.0
    return v


def _plan(n_children: int) -> ChunkPlan:
    children = tuple(
        ChildChunkPlan(seq=i, content=f"片段{i}", start=(i - 1) * 3, end=i * 3) for i in range(1, n_children + 1)
    )
    content = "".join(c.content for c in children)
    return ChunkPlan(parents=(ParentChunkPlan(seq=1, content=content, start=0, end=len(content), children=children),))


async def _run(conn: psycopg.AsyncConnection, kind: str, status: str) -> str:
    cur = await conn.execute(
        "INSERT INTO update_runs (kind, trigger, run_date, status, started_at)"
        " VALUES (%s, 'manual', %s, %s, %s) RETURNING id::text",
        (kind, DAY, status, T0),
    )
    return (await cur.fetchone())[0]


async def _doc(
    conn: psycopg.AsyncConnection, url: str, topic: str, minutes: int, *, chunks: int = 2,
    author: str | None = None, published: datetime | None = None, batch: str = DAY.isoformat(),
    run_id: str | None = None, build_site: str | None = None,
) -> str:
    plan = _plan(chunks)
    res = await ingest_document(
        conn,
        NewDocument(
            source_url=url, source_site="example.com", topic=topic, ingest_batch=batch,
            crawled_at=T0, content_hash="a" * 64, simhash=1, markdown=plan.full_text(), plan=plan,
            embeddings=[_vec(i) for i in range(chunks)], title=f"标题 {url}", author=author,
            published_at=published, build_site=build_site, run_id=run_id,  # type: ignore[arg-type]
        ),
    )
    await conn.execute(
        "UPDATE documents SET created_at = %s WHERE id = %s", (T0 + timedelta(minutes=minutes), res.document_id)
    )
    return str(res.document_id)


async def test_build_report_groups_orders_and_counts(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        earlier = await _run(db_conn, "daily", "failed")  # 同日先前运行
        current = await _run(db_conn, "daily", "running")
        initial = await _run(db_conn, "initial", "success")

        # 故意乱序入库：入库时间决定主题内顺序，主题顺序固定为 ai、音视频、java后端、前端
        d_front = await _doc(db_conn, "https://e.com/f1", "前端", 5, chunks=3)
        d_ai2 = await _doc(db_conn, "https://e.com/ai2", "ai", 30, author="  ", chunks=1)
        d_ai1 = await _doc(db_conn, "https://e.com/ai1", "ai", 10, author="张三", published=T0, chunks=4)
        await _doc(db_conn, "https://e.com/old", "ai", 1, batch=INITIAL_BATCH)  # 首次构建批次不计入

        await DiscardLedger(db_conn, earlier, DAY, CrawlMode.DAILY_UPDATE).record("https://x/1", "非主题", "无关")
        ledger = DiscardLedger(db_conn, current, DAY, CrawlMode.DAILY_UPDATE)
        await ledger.record("https://x/2", "非主题", "无关")
        await ledger.record("https://x/3", "超出配额", "满")
        # 同日首次构建的丢弃不计入每日日报
        await DiscardLedger(db_conn, initial, DAY, CrawlMode.INITIAL_BUILD).record("https://x/4", "抓取失败", "超时")

        report = await build_report(db_conn, current, status="success", ended_at=END)

    assert report.kind == "daily" and report.date == DAY and report.status == "success"
    assert (report.started_at, report.ended_at) == (T0, END)
    assert [t.topic for t in report.topics] == ["ai", "音视频", "java后端", "前端"]
    assert [d.doc_id for d in report.docs] == [d_ai1, d_ai2, d_front]
    assert [d.n for d in report.docs] == [1, 2, 3]
    ai, av, java, front = report.topics
    assert (ai.docs[0].author, ai.docs[0].published_at) == ("张三", report.docs[0].published_at)
    assert ai.docs[0].published_at != "未知"
    assert (ai.docs[1].author, ai.docs[1].published_at) == ("未知", "未知")
    # 配额使用等于实际入库数
    assert (ai.quota.pages_used, ai.quota.pages_quota, ai.quota.chunks_used, ai.quota.chunks_quota) == (2, 20, 5, 200)
    assert (front.quota.pages_used, front.quota.chunks_used) == (1, 3)
    assert not av.docs and not java.docs and av.quota.pages_used == 0
    assert report.total_docs == 3
    # 丢弃统计：12 类零填充，聚合当日全部每日更新运行
    assert list(report.discard_stats) == list(DISCARD_CATEGORIES)
    assert report.discard_stats["非主题"] == 2 and report.discard_stats["超出配额"] == 1
    assert report.discard_stats["抓取失败"] == 0 and sum(report.discard_stats.values()) == 3
    # 尚未提供摘要：标记生成失败
    assert report.summary_status == "failed"
    md = render_report_markdown(report)
    assert NO_NEW_TOPIC in md and "生成失败" in md


async def test_empty_day_has_no_llm_summary(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        run = await _run(db_conn, "daily", "running")
        report = await build_report(db_conn, run, status="partial", ended_at=END)
    assert report.total_docs == 0 and report.key_points == ()
    assert report.summary_text == NO_NEW_KNOWLEDGE and report.summary_status == "ok"
    assert all(t.docs == () for t in report.topics)
    md = render_report_markdown(report)
    assert NO_NEW_KNOWLEDGE in md and md.count(NO_NEW_TOPIC) == 5 and "部分成功" in md


async def test_summaries_and_key_points_validated(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        run = await _run(db_conn, "daily", "running")
        a = await _doc(db_conn, "https://e.com/a", "ai", 1)
        b = await _doc(db_conn, "https://e.com/b", "前端", 2)
        points = [KeyPoint("要点一", (1, 2)), KeyPoint("要点二", (2,))]
        report = await build_report(
            db_conn, run, status="success", ended_at=END,
            summaries={a: "摘要A", b: "摘要B"}, key_points=points,
        )
        with pytest.raises(ValueError):
            await build_report(db_conn, run, status="success", ended_at=END, key_points=[KeyPoint("越界", (3,))])
        with pytest.raises(ValueError):
            await build_report(db_conn, run, status="success", ended_at=END, key_points=[KeyPoint("无编号", ())])
        with pytest.raises(ValueError):
            await build_report(db_conn, run, status="failed", ended_at=END)  # type: ignore[arg-type]
    assert report.summary_status == "ok"
    assert [d.summary for d in report.docs] == ["摘要A", "摘要B"]
    md = render_report_markdown(report)
    for needle in ("摘要A", "要点一 [1][2]", "要点二 [2]", "[2] 标题 https://e.com/b", "页面 1 / 20"):
        assert needle in md
    assert Report.from_dict(report.to_dict()) == report


async def test_save_report_upserts_one_per_day_and_viewed_state(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        first_run = await _run(db_conn, "daily", "failed")
        await _doc(db_conn, "https://e.com/a", "ai", 1)
        first = await build_report(db_conn, first_run, status="partial", ended_at=END)
        stored1 = await save_report(db_conn, first)
        assert await count_unviewed(db_conn) == 1
        assert await mark_viewed(db_conn, DAY) is True
        assert await count_unviewed(db_conn) == 0
        assert await mark_viewed(db_conn, DAY + timedelta(days=1)) is False

        # 同日重复生成：替换而不是新增，并重新触发提醒
        second_run = await _run(db_conn, "daily", "running")
        await _doc(db_conn, "https://e.com/b", "前端", 2)
        second = await build_report(db_conn, second_run, status="success", ended_at=END)
        stored2 = await save_report(db_conn, second)
        cur = await db_conn.execute("SELECT count(*) FROM daily_reports WHERE report_date = %s", (DAY,))
        assert (await cur.fetchone())[0] == 1
        assert stored2.viewed_at is None and await count_unviewed(db_conn) == 1

        # 重新生成总结不改变提醒状态
        await mark_viewed(db_conn, DAY)
        doc_ids = {d.doc_id: f"摘要{d.n}" for d in stored2.report.docs}
        regenerated = apply_summaries(stored2.report, summaries=doc_ids, key_points=[KeyPoint("总结", (1, 2))])
        updated = await update_report_content(db_conn, regenerated)
        assert updated is not None and updated.viewed_at is not None
        loaded = await get_report(db_conn, DAY)
        items = await list_reports(db_conn)
        assert await get_report(db_conn, DAY + timedelta(days=1)) is None

    assert stored1.id == stored2.id and stored1.report.total_docs == 1 and stored2.report.total_docs == 2
    assert loaded is not None and loaded.report == regenerated and loaded.report.summary_status == "ok"
    assert [(i.report_date, i.kind, i.status, i.total_docs, i.summary_status) for i in items] == [
        (DAY, "daily", "success", 2, "ok")
    ]


async def test_initial_report_lists_sites_and_robots_separately(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        run = await _run(db_conn, "initial", "running")
        await db_conn.execute(
            "INSERT INTO build_sites (run_id, site_key, entry_url, status, docs_ingested, child_chunks, failed_count)"
            " VALUES (%s::uuid, 'cn.vuejs.org', 'https://cn.vuejs.org/guide/', 'done', 2, 7, 1),"
            "        (%s::uuid, 'docs.python.org', 'https://docs.python.org/3/', 'done', 0, 0, 0)",
            (run, run),
        )
        await db_conn.execute(
            "INSERT INTO crawl_queue (run_id, site_key, url, depth, status, error) VALUES"
            " (%s::uuid, 'cn.vuejs.org', 'https://cn.vuejs.org/bad', 1, 'failed', '抓取失败：超时'),"
            " (%s::uuid, 'cn.vuejs.org', 'https://cn.vuejs.org/robots', 1, 'discarded', 'robots 禁止'),"
            " (%s::uuid, 'cn.vuejs.org', 'https://cn.vuejs.org/ok', 1, 'done', NULL)",
            (run, run, run),
        )
        await _doc(db_conn, "https://cn.vuejs.org/a", "前端", 1, chunks=3, batch=INITIAL_BATCH, run_id=run)
        await _doc(db_conn, "https://cn.vuejs.org/b", "前端", 2, chunks=4, batch=INITIAL_BATCH, run_id=run)
        await DiscardLedger(db_conn, run, DAY, CrawlMode.INITIAL_BUILD).record("https://cn.vuejs.org/bad", "抓取失败", "超时")

        report = await build_initial_report(db_conn, run, status="partial", ended_at=END)
        stored = await save_report(db_conn, report)
        assert stored.report == report
        assert (await get_report(db_conn, DAY)) is None  # 不占用每日日报的位置
        again = await save_report(db_conn, report)  # 同一首次构建重复保存只保留一份
        cur = await db_conn.execute("SELECT count(*) FROM daily_reports WHERE kind = 'initial'")
        assert (await cur.fetchone())[0] == 1
        assert again.report.kind == "initial"

    vue, py = report.sites
    assert (vue.site_key, vue.docs, vue.child_chunks, vue.failed_count) == ("cn.vuejs.org", 2, 7, 1)
    assert [(f.url, f.reason) for f in vue.failed_urls] == [("https://cn.vuejs.org/bad", "抓取失败：超时")]
    assert py.failed_urls == () and report.total_docs == 2
    assert report.robots_denied == 1
    assert report.discard_stats["抓取失败"] == 1 and sum(report.discard_stats.values()) == 1  # robots 不在 12 类中
    assert all(t.quota is None for t in report.topics)
    front = report.topics[-1]
    assert (front.topic, front.doc_count, front.chunk_count) == ("前端", 2, 7)
    md = render_report_markdown(report)
    for needle in ("首次构建报告", "cn.vuejs.org", "https://cn.vuejs.org/bad", "不适用", "robots 禁止", "docs.python.org"):
        assert needle in md
