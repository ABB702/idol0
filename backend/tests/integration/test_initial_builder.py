"""首次构建集成测试（任务 12.25；真实测试库，假站点 / 假嵌入）。"""

from __future__ import annotations

import hashlib
from datetime import datetime

import pytest

from app.crawl.adapters.base import AdapterBase, FetchError, FetchErrorKind, RawPage
from app.db import queue_repo, update_repo
from app.events import EventBus
from app.graphs.update_nodes import EmbeddingGate
from app.settings.schema import Settings
from app.update.initial_builder import InitialBuilder

ENTRY = "https://cn.vuejs.org/guide/best-practices/production-deployment"
BASE = "https://cn.vuejs.org"


def _html(i: int, links: list[str]) -> bytes:
    words = " ".join(hashlib.sha256(f"{i}-{j}".encode()).hexdigest()[:10] for j in range(60))
    anchors = "".join(f'<a href="{href}">x</a>' for href in links)
    body = f"<p>页面{i}：{words} 技术内容正文，用于通过最短长度检查并保持互不相似。</p>" * 2
    return f"<html><head><title>页面{i}</title></head><body><article><h1>页面{i}</h1>{body}</article>{anchors}</body></html>".encode()


PAGES = {
    ENTRY: _html(0, ["/guide/a", "/guide/b", "/guide/a#frag", "/api/outside", "https://other.com/guide/x"]),
    f"{BASE}/guide/a": _html(1, ["/guide/b", "/guide/c"]),
    f"{BASE}/guide/b": _html(2, []),
    f"{BASE}/guide/c": _html(3, []),
}


class FakeAdapter(AdapterBase):
    def __init__(self, site_key: str) -> None:
        self.site_key = site_key

    async def fetch(self, url: str) -> RawPage:
        page = PAGES.get(url)
        if page is None:
            raise FetchError(FetchErrorKind.HTTP_STATUS, url, status_code=404)
        return RawPage(url, url, 200, {"content-type": "text/html; charset=utf-8"}, page)

    def main_node_selectors(self) -> list[str]:
        return ["article"]


class FakeRegistry:
    def adapter_for(self, site_key: str) -> FakeAdapter:
        return FakeAdapter(site_key)


class FakeEmbedding:
    def encode(self, texts):  # noqa: ANN001
        return [[1.0] + [0.0] * 1023 for _ in texts]


def _builder(db_pool) -> InitialBuilder:
    async def settings() -> Settings:
        return Settings()

    return InitialBuilder(
        pool=db_pool, registry=FakeRegistry(), embedding=FakeEmbedding(),
        embedding_gate=EmbeddingGate(None, EventBus()), settings_provider=settings, bus=EventBus(),
        clock=lambda: datetime(2026, 1, 5, 10, 0).astimezone(),
    )


@pytest.mark.asyncio
async def test_build_crawls_links_marks_failed_sites_and_completes(db_pool) -> None:
    builder = _builder(db_pool)
    run = await builder.ensure_started()
    assert run is not None
    await builder.wait()

    async with db_pool.connection() as conn:
        finished = await update_repo.get_run(conn, run.id)
        sites = {s.site_key: s for s in await queue_repo.list_sites(conn, run.id)}
        completion = await update_repo.get_build_completion(conn)
        cur = await conn.execute(
            "SELECT source_url, topic, ingest_batch, build_site FROM documents ORDER BY source_url"
        )
        docs = await cur.fetchall()
        cur = await conn.execute("SELECT count(*) FROM crawl_queue WHERE run_id = %s::uuid", (run.id,))
        queued = (await cur.fetchone())[0]

    # 入口 + a + b + c 共 4 篇，且只抓取符合前缀的链接；外站 / 其他前缀不入队
    assert [d[0] for d in docs] == sorted([ENTRY, f"{BASE}/guide/a", f"{BASE}/guide/b", f"{BASE}/guide/c"])
    assert all(d[1] == "前端" and d[2] == "首次构建" and d[3] == "cn.vuejs.org" for d in docs)
    vue = sites["cn.vuejs.org"]
    assert (vue.status, vue.docs_ingested, vue.pages_fetched, vue.failed_count) == ("done", 4, 4, 0)
    # 其余 4 个站点的入口抓取失败：标记构建失败，但不阻止完成
    assert all(s.status == "build_failed" for k, s in sites.items() if k != "cn.vuejs.org")
    assert completion is not None and finished.status == "partial"
    assert queued == 4 + 4  # vue 4 页 + 其他 4 个入口各 1 个

    # 完成后不会再次启动
    assert await builder.ensure_started() is None


@pytest.mark.asyncio
async def test_resume_resets_processing_and_does_not_duplicate(db_pool) -> None:
    builder = _builder(db_pool)
    async with db_pool.connection() as conn:
        run = await update_repo.create_run(conn, "initial", "startup", datetime(2026, 1, 5).date())
        await queue_repo.ensure_sites(conn, run.id, [("cn.vuejs.org", ENTRY)])
        item = await queue_repo.next_pending(conn, run.id, "cn.vuejs.org")  # 模拟关闭时处理中断
        assert item is not None
    resumed = await builder.ensure_started()
    assert resumed is not None and resumed.id == run.id
    await builder.wait()
    async with db_pool.connection() as conn:
        cur = await conn.execute("SELECT count(*) FROM documents WHERE source_url = %s", (ENTRY,))
        assert (await cur.fetchone())[0] == 1
