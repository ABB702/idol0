"""更新图节点库的集成测试（任务 12.23；真实测试库，假站点 / 假 LLM / 假嵌入）。

按节点顺序手动串联（等价于 12.24 的图），覆盖：入库成功、URL 重复、非白名单、抓取失败、
过滤丢弃、页面配额、嵌入模型未就绪时阻塞并恢复。
"""

from __future__ import annotations

import asyncio
import json
from datetime import date

import pytest

from app.config import AppConfig
from app.content.dedup import Deduplicator
from app.crawl.adapters.base import AdapterBase, Candidate, CrawlMode, FetchError, FetchErrorKind, RawPage
from app.db import update_repo
from app.events import EventBus
from app.graphs.update_nodes import (
    DAILY_NODE_ORDER,
    ArticleNodes,
    EmbeddingGate,
    PoolExecutor,
    UpdateEnv,
    route,
)
from app.settings.schema import Settings
from app.trace import TraceRecorder
from app.update.discard import DiscardLedger
from app.update.quota import QUOTAS, QuotaGate, QuotaUsage

DAY = date(2026, 1, 5)
SITE = "tech.meituan.com"
BODY = "".join(f"<p>第{i}段：这是一段用于测试的技术正文，包含足够多的文字内容以通过最短长度检查。</p>" for i in range(12))


def _html(title: str) -> bytes:
    return f"<html><head><title>{title}</title></head><body><article><h1>{title}</h1>{BODY}</article></body></html>".encode()


class FakeAdapter(AdapterBase):
    site_key = SITE

    def __init__(self, pages: dict[str, bytes | FetchError]) -> None:
        self.pages = pages

    async def fetch(self, url: str) -> RawPage:
        page = self.pages[url]
        if isinstance(page, FetchError):
            raise page
        return RawPage(url, url, 200, {"content-type": "text/html; charset=utf-8"}, page)

    def main_node_selectors(self) -> list[str]:
        return ["article"]


class FakeLLM:
    def __init__(self, **overrides: object) -> None:
        self.payload = {
            "article_type": "practice", "is_marketing": False, "is_lead_gen": False,
            "is_interview_drill": False, "official_account_hint": False, "topic": "前端", "reason": "ok",
        }
        self.payload.update(overrides)

    async def complete(self, messages, **kw):  # noqa: ANN001
        return json.dumps(self.payload)


class FakeEmbedding:
    def encode(self, texts):  # noqa: ANN001
        return [[1.0] + [0.0] * 1023 for _ in texts]


class FakeSignal:
    def __init__(self, ready: bool) -> None:
        self.ready = ready
        self.listeners = []

    def is_ready(self) -> bool:
        return self.ready

    def subscribe(self, listener):  # noqa: ANN001
        self.listeners.append(listener)
        return lambda: self.listeners.remove(listener)

    def set_ready(self) -> None:
        self.ready = True
        for listener in list(self.listeners):
            listener(True)


async def _env(db_pool, adapter, *, llm=None, signal=None, gate=None) -> UpdateEnv:
    async with db_pool.connection() as conn:
        run = await update_repo.create_run(conn, "daily", "manual", DAY)
    executor = PoolExecutor(db_pool)
    settings = Settings()

    async def provider() -> Settings:
        return settings

    ledger = DiscardLedger(executor, run.id, DAY, CrawlMode.DAILY_UPDATE)
    return UpdateEnv(
        pool=db_pool, mode=CrawlMode.DAILY_UPDATE, run_id=run.id, run_date=DAY,
        settings_provider=provider, adapter_for=lambda site: adapter, llm=llm or FakeLLM(),
        embedding=FakeEmbedding(), embedding_gate=EmbeddingGate(signal, EventBus(), poll=0.05),
        ledger=ledger, dedup=Deduplicator(executor, mode=CrawlMode.DAILY_UPDATE),
        recorder=TraceRecorder(None, "daily", run.id), gate=gate or QuotaGate(),
    )


async def _process(env: UpdateEnv, url: str):
    nodes = ArticleNodes(env)
    ctx = {"url": url, "site": SITE, "candidate": Candidate(url, "标题", SITE)}
    for name in DAILY_NODE_ORDER:
        ctx.update(await getattr(nodes, name)(ctx))
        if route(ctx) == "record_outcome":
            break
    await nodes.record_outcome(ctx)
    return ctx["outcome"]


async def _count(db_pool, sql: str, *params) -> int:
    async with db_pool.connection() as conn:
        cur = await conn.execute(sql, params)
        return (await cur.fetchone())[0]


@pytest.mark.asyncio
async def test_ingest_then_duplicates_and_discards(db_pool) -> None:
    ok_url = "https://tech.meituan.com/2026/01/a.html"
    bad_url = "https://tech.meituan.com/2026/01/bad.html"
    pages = {
        ok_url: _html("文章 A"),
        bad_url: FetchError(FetchErrorKind.TIMEOUT, bad_url),
    }
    env = await _env(db_pool, FakeAdapter(pages))

    out = await _process(env, ok_url)
    assert out.kind == "ingested" and out.topic == "前端" and out.child_count >= 1
    assert await _count(db_pool, "SELECT count(*) FROM documents WHERE ingest_batch = %s", DAY.isoformat()) == 1

    # 同任务内再次出现：跳过，不计入任何类别
    assert (await _process(env, ok_url)).kind == "skipped"
    # 非白名单
    out = await _process(env, "https://example.com/x")
    assert (out.kind, out.category) == ("discarded", "非白名单")
    # 抓取失败
    out = await _process(env, bad_url)
    assert out.kind == "discarded" and out.fetch_error is not None
    cats = dict(await _fetch_counts(db_pool, env.run_id))
    assert cats == {"非白名单": 1, "抓取失败": 1}


async def _fetch_counts(db_pool, run_id):
    async with db_pool.connection() as conn:
        cur = await conn.execute(
            "SELECT category, count(*) FROM discard_records WHERE run_id = %s::uuid GROUP BY category", (run_id,)
        )
        return await cur.fetchall()


@pytest.mark.asyncio
async def test_filter_discards_marketing(db_pool) -> None:
    url = "https://tech.meituan.com/2026/01/m.html"
    env = await _env(db_pool, FakeAdapter({url: _html("营销")}), llm=FakeLLM(is_marketing=True))
    out = await _process(env, url)
    assert (out.kind, out.category) == ("discarded", "营销广告")


@pytest.mark.asyncio
async def test_page_quota_exceeded(db_pool) -> None:
    url2 = "https://tech.meituan.com/2026/01/q.html"
    full = QuotaGate({"前端": QuotaUsage(pages=QUOTAS["前端"][0], chunks=0)})
    env = await _env(db_pool, FakeAdapter({url2: _html("配额")}), gate=full)
    out = await _process(env, url2)
    assert (out.kind, out.category) == ("discarded", "超出配额")
    assert await _count(db_pool, "SELECT count(*) FROM documents") == 0


@pytest.mark.asyncio
async def test_embed_blocks_until_model_ready(db_pool) -> None:
    url = "https://tech.meituan.com/2026/01/e.html"
    signal = FakeSignal(ready=False)
    env = await _env(db_pool, FakeAdapter({url: _html("嵌入")}), signal=signal)
    task = asyncio.create_task(_process(env, url))
    await asyncio.sleep(0.3)
    assert not task.done()  # 阻塞等待，未丢弃也未入库
    assert await _count(db_pool, "SELECT count(*) FROM documents") == 0
    signal.set_ready()
    out = await asyncio.wait_for(task, 10)
    assert out.kind == "ingested"


_ = AppConfig  # 保留导入以便与其他集成测试保持一致的夹具环境
