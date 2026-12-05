"""每日更新执行器集成测试（任务 12.24；真实测试库，假站点 / 假 LLM / 假嵌入）。"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from typing import Any

import pytest

from app.crawl.adapters.base import AdapterBase, Candidate, FetchError, FetchErrorKind, RawPage
from app.crawl.registry import DiscoveryResult
from app.db import update_repo
from app.events import EventBus
from app.graphs.update_graph import DailyUpdater
from app.graphs.update_nodes import EmbeddingGate
from app.settings.schema import Settings
from app.update import report as report_mod

SITE = "tech.meituan.com"
DAY = date(2026, 1, 5)


def _page(i: int) -> bytes:
    words = " ".join(hashlib.sha256(f"{i}-{j}".encode()).hexdigest()[:10] for j in range(60))
    paras = "".join(f"<p>段落{i}-{k}：{words[k * 40:(k + 1) * 40 + 200]} 技术内容正文</p>" for k in range(2))
    return f"<html><head><title>文章{i}</title></head><body><article><h1>文章{i}</h1>{paras}</article></body></html>".encode()


class FakeAdapter(AdapterBase):
    site_key = SITE

    def __init__(self, bad: set[str]) -> None:
        self.bad = bad

    async def fetch(self, url: str) -> RawPage:
        if url in self.bad:
            raise FetchError(FetchErrorKind.TIMEOUT, url)
        i = int(url.rsplit("/", 1)[1].split(".")[0])
        return RawPage(url, url, 200, {"content-type": "text/html; charset=utf-8"}, _page(i))

    def main_node_selectors(self) -> list[str]:
        return ["article"]


class FakeRegistry:
    def __init__(self, count: int, bad: set[str] | None = None, errors: list[str] | None = None) -> None:
        self.adapter = FakeAdapter(bad or set())
        self.count, self.errors = count, errors or []

    def adapter_for(self, site_key: str) -> FakeAdapter:
        return self.adapter

    async def discover_candidates(self, topic: str, limit: int) -> DiscoveryResult:
        if topic != "前端":
            return DiscoveryResult()
        cands = [Candidate(f"https://{SITE}/2026/01/{i}.html", f"文章{i}", SITE) for i in range(self.count)]
        return DiscoveryResult(cands[:limit], list(self.errors))


class FakeLLM:
    async def complete(self, messages: Any, **kw: Any) -> str:
        if kw.get("call_type") == "report_summary":
            body = messages[-1]["content"]
            total = body.count("【文章")
            return json.dumps(
                {
                    "summaries": [{"n": i, "summary": f"摘要{i}"} for i in range(1, total + 1)],
                    "key_points": [{"text": "要点", "refs": [1]}],
                }
            )
        return json.dumps(
            {"article_type": "practice", "is_marketing": False, "is_lead_gen": False,
             "is_interview_drill": False, "official_account_hint": False, "topic": "前端", "reason": "ok"}
        )


class FakeEmbedding:
    def encode(self, texts):  # noqa: ANN001
        return [[1.0] + [0.0] * 1023 for _ in texts]


async def _run(db_pool, registry: FakeRegistry):
    async def settings() -> Settings:
        return Settings()

    bus = EventBus()
    async with db_pool.connection() as conn:
        run = await update_repo.create_run(conn, "daily", "manual", DAY)
    updater = DailyUpdater(
        pool=db_pool, registry=registry, llm=FakeLLM(), embedding=FakeEmbedding(),
        embedding_gate=EmbeddingGate(None, bus), settings_provider=settings, bus=bus,
        clock=lambda: datetime(2026, 1, 5, 10, 0).astimezone(),
    )
    await updater.run(run)
    async with db_pool.connection() as conn:
        finished = await update_repo.get_run(conn, run.id)
        stored = await report_mod.get_report(conn, DAY)
        cur = await conn.execute("SELECT count(*) FROM documents WHERE ingest_batch = %s", (DAY.isoformat(),))
        docs = (await cur.fetchone())[0]
    return finished, stored, docs


@pytest.mark.asyncio
async def test_page_quota_caps_ingest_and_report_generated(db_pool) -> None:
    finished, stored, docs = await _run(db_pool, FakeRegistry(8))
    assert finished.status == "success"
    assert docs == 5  # 前端每日页面配额 5，到达后停止处理该主题
    assert stored is not None
    assert stored.report.total_docs == 5 and stored.report.summary_status == "ok"
    assert stored.report.status == "success"


@pytest.mark.asyncio
async def test_article_failure_makes_partial(db_pool) -> None:
    bad = {f"https://{SITE}/2026/01/1.html"}
    finished, stored, docs = await _run(db_pool, FakeRegistry(3, bad))
    assert finished.status == "partial" and docs == 2
    assert stored is not None and stored.report.discard_stats["抓取失败"] == 1


@pytest.mark.asyncio
async def test_no_candidates_still_succeeds_with_empty_report(db_pool) -> None:
    finished, stored, docs = await _run(db_pool, FakeRegistry(0))
    assert finished.status == "success" and docs == 0
    assert stored is not None and stored.report.total_docs == 0
    assert stored.report.summary_text == "今日无新增知识"


@pytest.mark.asyncio
async def test_discovery_errors_make_partial(db_pool) -> None:
    finished, _, _ = await _run(db_pool, FakeRegistry(1, errors=["juejin.cn：网络错误"]))
    assert finished.status == "partial"
