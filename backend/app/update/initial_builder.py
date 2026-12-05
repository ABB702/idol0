"""Initial_Builder：知识库首次构建（任务 12.25；需求 12.1、12.2、12.4、12.6–12.13）。

流程
====

1. ``start`` 创建（或恢复）一条 ``kind=initial`` 的运行记录：把 5 个入口 URL 入队（深度 0），
   恢复时把 ``processing`` 的队列项重置为 ``pending``（关闭时处理中断的页面没有任何部分写入，重新抓取）；
2. 依次处理每个入口站点：按（深度，入队顺序）取待抓取 URL，经单篇流水线（与每日更新共用节点库，首次构建没有
   白名单 / 过滤 / 配额）入库；成功抓取的页面抽取链接，经 ``normalize_url`` 与 ``accept_link`` 过滤后以深度 +1 入队；
3. 站点结束条件：已抓取页面数达到站点上限，或没有深度不超过上限的待抓取 URL（需求 12.11）；
   入口 URL 本身抓取 / 解析失败则该站点为"构建失败"，不阻止其余站点（需求 12.13）；
4. 全部站点结束后写入 ``build_completion`` 与首次构建报告，运行记录置为 ``success``（无失败）或 ``partial``。

约定
====

- Document 主题：Vue / React / Electron / Uniapp → "前端"，LangChain → "ai"；批次"首次构建"，不计入每日配额；
- 同一次运行内按规范化 URL 去重（``crawl_queue`` 的唯一约束），每个规范化 URL 至多抓取一次；
- "重新执行首次构建"（``rebuild=True``）清除完成记录后新建运行，同 URL 的首次构建批次文档被替换，
  每日批次文档不受影响；
- 已抓取页面数 = 已处理（done / failed / discarded）的队列项数，恢复后在原计数基础上继续累计；
- 进度每处理一个页面持久化一次，并通过 ``build_progress`` 事件推送（至多每秒一次）。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

from app.content.dedup import Deduplicator
from app.content.url_norm import normalize_url
from app.crawl.adapters.base import ROBOTS_DENIED_LABEL, CrawlMode
from app.crawl.adapters.docs import extract_links
from app.crawl.link_filter import SiteLinkConfig, accept_link, site_configs_from_settings
from app.db import queue_repo, update_repo
from app.db.update_repo import UpdateRun
from app.events import EventBus
from app.graphs.update_graph import build_update_graph
from app.graphs.update_nodes import (
    ArticleNodes,
    EmbeddingGate,
    Outcome,
    PoolExecutor,
    UpdateEnv,
)
from app.settings.schema import INITIAL_SITES, SITE_SPECS, Settings
from app.trace import TraceRecorder, describe_error
from app.update import report as report_mod
from app.update.discard import DiscardLedger, FailureStep, category_for_step

logger = logging.getLogger(__name__)

__all__ = ["EVENT_BUILD_PROGRESS", "InitialBuilder"]

EVENT_BUILD_PROGRESS = "build_progress"
PROGRESS_MIN_INTERVAL = 1.0


class InitialBuilder:
    def __init__(
        self,
        *,
        pool: Any,
        registry: Any,
        embedding: Any,
        embedding_gate: EmbeddingGate,
        settings_provider: Callable[[], Awaitable[Settings]],
        bus: EventBus,
        clock: Callable[[], datetime] = lambda: datetime.now().astimezone(),
    ) -> None:
        self._pool = pool
        self._registry = registry
        self._embedding = embedding
        self._gate = embedding_gate
        self._settings_provider = settings_provider
        self._bus = bus
        self._clock = clock
        self._task: asyncio.Task[None] | None = None
        self._last_publish = 0.0

    # ------------------------------------------------------------------ 状态与启动

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def is_complete(self) -> bool:
        async with self._pool.connection() as conn:
            return await update_repo.get_build_completion(conn) is not None

    async def ensure_started(self, *, trigger: str = "startup") -> UpdateRun | None:
        """条件满足时启动（或恢复）首次构建：没有完成记录、没有其他任务执行中。已在运行 / 已完成返回 ``None``。

        嵌入模型是否就绪由调用方判断（需求 12.1）。
        """
        if self.running:
            return None
        async with self._pool.connection() as conn:
            if await update_repo.get_build_completion(conn) is not None:
                return None
            existing = await update_repo.get_running_run(conn)
            if existing is not None and existing.kind != "initial":
                return None  # 每日更新执行中：稍后再判断
            run = existing or await update_repo.create_run(conn, "initial", trigger, self._clock().date())
        self._launch(run)
        return run

    async def rebuild(self) -> UpdateRun:
        """"重新执行首次构建"：清除完成记录与进度并重新开始。构建或更新进行中抛出 ``RunAlreadyRunning``。"""
        if self.running:
            raise update_repo.RunAlreadyRunning()
        async with self._pool.connection() as conn:
            if await update_repo.get_running_run(conn) is not None:
                raise update_repo.RunAlreadyRunning()
            async with conn.transaction():
                await conn.execute("DELETE FROM build_completion")
                run = await update_repo.create_run(conn, "initial", "rebuild", self._clock().date())
        self._launch(run)
        return run

    def _launch(self, run: UpdateRun) -> None:
        self._task = asyncio.create_task(self._supervise(run), name=f"initial-build-{run.id}")

    async def wait(self) -> None:
        """等待当前构建结束（测试用）。"""
        if self._task is not None:
            await asyncio.shield(self._task)

    async def aclose(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    # ------------------------------------------------------------------ 运行

    async def _supervise(self, run: UpdateRun) -> None:
        try:
            await self.run(run)
        except asyncio.CancelledError:
            # 应用关闭：保持 running，下次健康检查通过后从持久化队列继续（需求 12.8）
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("首次构建异常终止")
            try:
                async with self._pool.connection() as conn:
                    await update_repo.finish_run(conn, run.id, "failed", failure_reason=describe_error(exc))
            except Exception:  # noqa: BLE001
                logger.exception("无法把首次构建记录标记为失败")

    async def run(self, run: UpdateRun) -> None:
        settings = await self._settings_provider()
        executor = PoolExecutor(self._pool)
        recorder = TraceRecorder(self._pool, "initial", run.id)
        await recorder.start()
        ledger = await DiscardLedger.open(executor, run.id, run.run_date, CrawlMode.INITIAL_BUILD)  # type: ignore[arg-type]
        dedup = Deduplicator(
            executor, mode=CrawlMode.INITIAL_BUILD, threshold=settings.cleaning.similarity_threshold  # type: ignore[arg-type]
        )

        async def provider() -> Settings:
            return await self._settings_provider()

        env = UpdateEnv(
            pool=self._pool,
            mode=CrawlMode.INITIAL_BUILD,
            run_id=run.id,
            run_date=run.run_date,
            settings_provider=provider,
            adapter_for=self._registry.adapter_for,
            llm=None,
            embedding=self._embedding,
            embedding_gate=self._gate,
            ledger=ledger,
            dedup=dedup,
            recorder=recorder,
            initial_topic=lambda site: (SITE_SPECS[site].topic, site),
            clock=self._clock,
        )
        graph = build_update_graph("initial", ArticleNodes(env))

        async with self._pool.connection() as conn:
            await queue_repo.ensure_sites(conn, run.id, [(s.key, s.entry_url) for s in INITIAL_SITES])
            reset = await queue_repo.reset_processing(conn, run.id)
        if reset:
            logger.info("首次构建恢复：%d 个处理中断的页面将重新抓取", reset)

        for spec in INITIAL_SITES:
            await self._build_site(run, spec.key, env, graph)

        await self._complete(run)

    async def _site_config(self, site_key: str) -> SiteLinkConfig:
        settings = await self._settings_provider()
        return site_configs_from_settings(settings.initial_build.sites)[site_key]

    async def _build_site(self, run: UpdateRun, site_key: str, env: UpdateEnv, graph: Any) -> None:
        cfg = await self._site_config(site_key)
        async with self._pool.connection() as conn:
            progress = {p.site_key: p for p in await queue_repo.list_sites(conn, run.id)}[site_key]
            if progress.status in ("done", "build_failed"):
                return
            await queue_repo.set_site_status(conn, run.id, site_key, "running")
        pages = progress.pages_fetched
        entry_failure: str | None = None

        while pages < cfg.max_pages:
            async with self._pool.connection() as conn:
                item = await queue_repo.next_pending(conn, run.id, site_key)
            if item is None:
                break
            pages += 1
            outcome, state = await self._process(graph, env, item.site_key, item.url, item.depth)
            await self._record_item(run, item, outcome, state, cfg)
            if item.depth == 0 and outcome.kind == "discarded" and outcome.step is not None:
                entry_failure = entry_failure or outcome.reason or "入口页面处理失败"
            await self._publish(run.id, site_key)

        async with self._pool.connection() as conn:
            if entry_failure is not None:
                await queue_repo.set_site_status(conn, run.id, site_key, "build_failed", entry_failure)
            else:
                await queue_repo.set_site_status(conn, run.id, site_key, "done")
        await self._publish(run.id, site_key, force=True)

    async def _process(
        self, graph: Any, env: UpdateEnv, site_key: str, url: str, depth: int
    ) -> tuple[Outcome, dict[str, Any]]:
        ctx = {"url": url, "site": site_key, "depth": depth, "timings": []}
        try:
            state = await graph.ainvoke(ctx)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 单页异常不能中断整个构建
            logger.error("首次构建处理页面失败（%s）：%s", url, describe_error(exc))
            return Outcome("discarded", step=FailureStep.INGEST, reason=describe_error(exc)), {}
        return state["outcome"], state

    async def _record_item(
        self, run: UpdateRun, item: queue_repo.QueueItem, outcome: Outcome, state: dict[str, Any], cfg: SiteLinkConfig
    ) -> None:
        robots = (
            outcome.fetch_error is not None
            and outcome.fetch_error.discard_category(CrawlMode.INITIAL_BUILD) == ROBOTS_DENIED_LABEL
        )
        failed = (
            outcome.kind == "discarded" and not robots and (outcome.step is not None or outcome.fetch_error is not None)
        )
        error: str | None
        if outcome.kind in ("ingested", "skipped"):
            status, error = "done", None
        elif robots:  # robots 禁止不是丢弃类别，也不计入失败数（需求 12.5）
            status, error = "discarded", f"{ROBOTS_DENIED_LABEL}：{outcome.reason}"
        elif failed:
            category = category_for_step(outcome.step) if outcome.step is not None else "抓取失败"
            status, error = "failed", f"{category}：{outcome.reason}"
        else:
            status, error = "discarded", outcome.reason or outcome.category

        # 成功抓取的页面抽取链接并入队（深度 +1，不超过站点最大深度）
        new_links: list[str] = []
        raw = state.get("raw")
        if raw is not None and item.depth < cfg.max_depth:
            tracking = (await self._settings_provider()).cleaning.tracking_params
            for link in extract_links(raw.content, raw.final_url):
                norm = normalize_url(link, tracking)
                if norm.valid and norm.url and accept_link(norm.url, cfg):
                    new_links.append(norm.url)

        async with self._pool.connection() as conn:
            async with conn.transaction():
                await queue_repo.finish_item(conn, item.id, status, error)
                await queue_repo.bump_site(
                    conn,
                    run.id,
                    item.site_key,
                    pages=1,
                    docs=1 if outcome.kind == "ingested" else 0,
                    chunks=outcome.child_count if outcome.kind == "ingested" else 0,
                    failed=1 if failed else 0,
                )
                if new_links:
                    await queue_repo.enqueue(conn, run.id, item.site_key, new_links, item.depth + 1)

    async def _publish(self, run_id: str, current_site: str, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_publish < PROGRESS_MIN_INTERVAL:
            return
        self._last_publish = now
        try:
            async with self._pool.connection() as conn:
                sites = await queue_repo.list_sites(conn, run_id)
        except Exception:  # noqa: BLE001
            return
        self._bus.publish(EVENT_BUILD_PROGRESS, build_progress_payload(run_id, current_site, sites))

    async def _complete(self, run: UpdateRun) -> None:
        async with self._pool.connection() as conn:
            sites = await queue_repo.list_sites(conn, run.id)
        has_failure = any(s.failed_count > 0 or s.status == "build_failed" for s in sites)
        status = "partial" if has_failure else "success"
        ended_at = self._clock()
        async with self._pool.connection() as conn:
            report = await report_mod.build_initial_report(conn, run.id, status=status, ended_at=ended_at)
            async with conn.transaction():
                await report_mod.save_report(conn, report)
                await conn.execute(
                    "INSERT INTO build_completion (id, run_id, completed_at) VALUES (1, %s::uuid, %s)"
                    " ON CONFLICT (id) DO UPDATE SET run_id = EXCLUDED.run_id, completed_at = EXCLUDED.completed_at",
                    (run.id, ended_at),
                )
                await update_repo.finish_run(conn, run.id, status, ended_at=ended_at)
        self._bus.publish(EVENT_BUILD_PROGRESS, build_progress_payload(run.id, None, sites, finished=True, status=status))
        self._bus.publish("report_ready", {"date": run.run_date.isoformat(), "status": status, "kind": "initial"})


def build_progress_payload(
    run_id: str,
    current_site: str | None,
    sites: list[queue_repo.SiteProgress],
    *,
    finished: bool = False,
    status: str | None = None,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "current_site": current_site,
        "finished": finished,
        "status": status,
        "pages_fetched": sum(s.pages_fetched for s in sites),
        "docs_ingested": sum(s.docs_ingested for s in sites),
        "child_chunks": sum(s.child_chunks for s in sites),
        "failed_count": sum(s.failed_count for s in sites),
        "sites": [
            {
                "site_key": s.site_key,
                "status": s.status,
                "pages_fetched": s.pages_fetched,
                "docs_ingested": s.docs_ingested,
                "child_chunks": s.child_chunks,
                "failed_count": s.failed_count,
                "failure_reason": s.failure_reason,
            }
            for s in sites
        ],
    }
