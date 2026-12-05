"""更新图与每日更新执行器（任务 12.24；需求 13.3、14.3、14.8、14.11、16.1、19.2、19.3、19.7）。

``build_update_graph(kind, nodes, ...)``
========================================

- ``"initial"``：单篇文章流水线（``check_url → fetch → … → ingest → record_outcome``）。首次构建的 Initial_Builder
  对队列中的每个 URL 调用一次（见任务 12.25）。
- ``"daily"``：在单篇流水线之外加上主题循环::

      next_topic ─(无主题)→ END
          │  发现候选（各站点轮转合并，数量不超过 页面配额 × 候选倍数，默认 5 倍）
          ▼
      next_article ─(主题页面 / chunk 配额已满，或候选耗尽)→ next_topic
          │  取下一篇候选
          ▼
      check_url → fetch → parse → clean → filter_classify → check_pages → chunk → check_chunks → embed → ingest
          │（任一节点产生终态即跳到 record_outcome）
          ▼
      record_outcome → next_article

  主题按 ai、音视频、java后端、前端 的顺序处理；某主题发现候选失败只记录原因并继续下一主题。图的
  ``recursion_limit`` 设为 5000（单篇约 10 个节点，每日候选可达数百篇）。

``DailyUpdater.run(run)`` 是 Update_Scheduler 的 ``run_daily`` 回调：执行图 → 生成日报（含摘要与要点）→
把记录流转到终态：

- ``success``：全部步骤完成（含日报生成），没有单篇文章失败；
- ``partial``：全部步骤完成，但至少 1 篇文章抓取 / 解析 / 过滤 / 入库失败，或某站点候选发现失败；
- ``failed``：在日报生成前终止——日报生成失败，或入库阶段因 PostgreSQL 不可访问而一篇文章都未能处理；已入库的内容保留；
- 取消（应用关闭）时 ``CancelledError`` 向上传播，由调度器把记录标为 ``interrupted``；中断前已入库的文章计入当日配额。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.crawl.adapters.base import Candidate, CrawlMode
from app.crawl.registry import DiscoveryResult
from app.db import update_repo
from app.db.update_repo import UpdateRun
from app.events import EventBus
from app.graphs.update_nodes import (
    DAILY_NODE_ORDER,
    INITIAL_NODE_ORDER,
    ArticleCtx,
    ArticleNodes,
    EmbeddingGate,
    PoolExecutor,
    UpdateEnv,
    route,
)
from app.content.dedup import Deduplicator
from app.settings.schema import Settings
from app.trace import TraceRecorder, describe_error
from app.update import report as report_mod
from app.update.discard import DiscardLedger
from app.update.quota import QUOTAS, TOPICS, QuotaGate, load_used
from app.update.report_llm import fetch_document_excerpts, generate_report_summary

logger = logging.getLogger(__name__)

__all__ = [
    "RECURSION_LIMIT",
    "DEFAULT_CANDIDATE_FACTOR",
    "DailyUpdater",
    "UpdateState",
    "build_update_graph",
]

RECURSION_LIMIT = 5000
DEFAULT_CANDIDATE_FACTOR = 5  # 候选数上限 = 主题页面配额 × 倍数（需求 14.3）

EVENT_UPDATE_STATUS = "update_status"
EVENT_UPDATE_FAILED = "update_failed"
EVENT_REPORT_READY = "report_ready"

Discover = Callable[[str, int], Awaitable[DiscoveryResult]]

# 每篇文章开始前需要清空的字段（避免上一篇文章的数据泄漏到下一篇）
_ARTICLE_FIELDS = (
    "normalized_url", "raw", "document", "markdown", "content_hash", "simhash",
    "topic", "chunks", "embeddings", "outcome", "settings",
)


class UpdateState(ArticleCtx, total=False):
    topic_queue: list[str]
    cur_topic: str | None
    pending: list[Candidate]
    active: bool


def _reset_article(extra: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {k: None for k in _ARTICLE_FIELDS}
    out["timings"] = []
    out.update(extra)
    return out


def _add_article_nodes(
    graph: StateGraph, nodes: ArticleNodes, order: Sequence[str], *, entry: str | None, after_record: str
) -> None:
    """添加单篇流水线的节点与边：每个节点之后，出现终态就跳到 record_outcome，其后接 ``after_record``。

    ``entry`` 为 None 时不添加入口边（调用方自行用条件边进入第一个节点）。
    """
    for name in order:
        graph.add_node(name, getattr(nodes, name))
    graph.add_node("record_outcome", nodes.record_outcome)
    if entry is not None:
        graph.add_edge(entry, order[0])
    for i, name in enumerate(order):
        following = order[i + 1] if i + 1 < len(order) else "record_outcome"
        graph.add_conditional_edges(name, route, {"record_outcome": "record_outcome", "next": following})
    graph.add_edge("record_outcome", after_record)


def build_update_graph(
    kind: Literal["daily", "initial"],
    nodes: ArticleNodes,
    *,
    discover: Discover | None = None,
    candidate_factor: int = DEFAULT_CANDIDATE_FACTOR,
    on_discovery: Callable[[str, DiscoveryResult], Awaitable[None]] | None = None,
) -> Any:
    """编译更新图（见模块说明）。``daily`` 需要 ``discover``。"""
    env = nodes.env
    if kind == "initial":
        graph = StateGraph(ArticleCtx)
        _add_article_nodes(graph, nodes, INITIAL_NODE_ORDER, entry=START, after_record=END)
        return graph.compile()

    if discover is None:
        raise ValueError("每日更新图需要候选发现函数 discover")
    gate = env.gate
    assert gate is not None, "每日更新需要配额闸门"

    async def next_topic(state: UpdateState) -> dict[str, Any]:
        queue = list(state.get("topic_queue", []))
        if not queue:
            return {"cur_topic": None, "pending": [], "active": False}
        topic = queue.pop(0)
        limit = QUOTAS[topic][0] * candidate_factor
        try:
            found = await discover(topic, limit)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 某主题处理失败：记录原因并继续下一主题
            logger.error("主题 %s 候选发现失败：%s", topic, describe_error(exc))
            found = DiscoveryResult(errors=[describe_error(exc)])
        if on_discovery is not None:
            await on_discovery(topic, found)
        return {"topic_queue": queue, "cur_topic": topic, "pending": list(found.candidates)}

    def after_topic(state: UpdateState) -> str:
        return "end" if state.get("cur_topic") is None else "next_article"

    async def next_article(state: UpdateState) -> dict[str, Any]:
        topic = state["cur_topic"]
        pending = list(state.get("pending", []))
        if topic is None or not pending or gate.topic_finished(topic):
            return {"active": False}
        cand = pending.pop(0)
        return _reset_article(
            {
                "active": True,
                "pending": pending,
                "url": cand.url,
                "site": cand.site_key,
                "candidate": cand,
                "account_token": cand.account_token,
                "depth": 0,
            }
        )

    def after_article(state: UpdateState) -> str:
        return "check_url" if state.get("active") else "next_topic"

    graph = StateGraph(UpdateState)
    graph.add_node("next_topic", next_topic)
    graph.add_node("next_article", next_article)
    graph.add_edge(START, "next_topic")
    graph.add_conditional_edges("next_topic", after_topic, {"end": END, "next_article": "next_article"})
    graph.add_conditional_edges("next_article", after_article, {"check_url": "check_url", "next_topic": "next_topic"})
    _add_article_nodes(graph, nodes, DAILY_NODE_ORDER, entry=None, after_record="next_article")
    return graph.compile()


# --------------------------------------------------------------------------- 执行器


class DailyUpdater:
    """每日更新执行器：把图、日报与记录流转串起来。"""

    def __init__(
        self,
        *,
        pool: Any,
        registry: Any,
        llm: Any,
        embedding: Any,
        embedding_gate: EmbeddingGate,
        settings_provider: Callable[[], Awaitable[Settings]],
        bus: EventBus,
        candidate_factor: int = DEFAULT_CANDIDATE_FACTOR,
        clock: Callable[[], datetime] = lambda: datetime.now().astimezone(),
    ) -> None:
        self._pool = pool
        self._registry = registry
        self._llm = llm
        self._embedding = embedding
        self._embedding_gate = embedding_gate
        self._settings_provider = settings_provider
        self._bus = bus
        self._candidate_factor = candidate_factor
        self._clock = clock

    async def run(self, run: UpdateRun) -> None:
        """Update_Scheduler 的 ``run_daily`` 回调。负责把记录流转到终态；取消向上传播。"""
        self._bus.publish(EVENT_UPDATE_STATUS, {"run_id": run.id, "kind": "daily", "status": "running"})
        recorder = TraceRecorder(self._pool, "daily", run.id)
        await recorder.start()
        discovery_errors: list[str] = []
        env: UpdateEnv | None = None
        try:
            env, graph = await self._prepare(run, recorder, discovery_errors)
            await graph.ainvoke(
                {"topic_queue": list(TOPICS), "cur_topic": None, "pending": []},
                {"recursion_limit": RECURSION_LIMIT},
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("每日更新流程异常终止")
            await self._fail(run, f"更新流程异常终止：{describe_error(exc)}")
            return

        stats = env.stats
        if stats["db_errors"] > 0 and stats["ingested"] == 0:
            await self._fail(run, "PostgreSQL 不可访问，一篇文章都未能处理")
            return
        status = "partial" if stats["failed"] > 0 or discovery_errors else "success"
        try:
            await self._finish_with_report(run, status)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("日报生成失败")
            await self._fail(run, f"日报生成失败：{describe_error(exc)}")

    # -- 内部 ------------------------------------------------------------- #

    async def _prepare(
        self, run: UpdateRun, recorder: TraceRecorder, discovery_errors: list[str]
    ) -> tuple[UpdateEnv, Any]:
        settings = await self._settings_provider()
        executor = PoolExecutor(self._pool)
        async with self._pool.connection() as conn:
            used = await load_used(conn, run.run_date)
        gate = QuotaGate(used)
        ledger = DiscardLedger(executor, run.id, run.run_date, CrawlMode.DAILY_UPDATE)  # type: ignore[arg-type]
        dedup = Deduplicator(executor, mode=CrawlMode.DAILY_UPDATE, threshold=settings.cleaning.similarity_threshold)  # type: ignore[arg-type]

        async def provider() -> Settings:
            return await self._settings_provider()

        async def on_progress(stats: dict[str, int]) -> None:
            async with self._pool.connection() as conn:
                await update_repo.update_progress(conn, run.id, stats)
            self._bus.publish(
                EVENT_UPDATE_STATUS, {"run_id": run.id, "kind": "daily", "status": "running", "progress": stats}
            )

        env = UpdateEnv(
            pool=self._pool,
            mode=CrawlMode.DAILY_UPDATE,
            run_id=run.id,
            run_date=run.run_date,
            settings_provider=provider,
            adapter_for=self._registry.adapter_for,
            llm=self._llm,
            embedding=self._embedding,
            embedding_gate=self._embedding_gate,
            ledger=ledger,
            dedup=dedup,
            recorder=recorder,
            gate=gate,
            clock=self._clock,
            on_progress=on_progress,
        )

        async def on_discovery(topic: str, found: DiscoveryResult) -> None:
            if found.errors:
                discovery_errors.extend(found.errors)
            await recorder.record(
                "discover",
                "failed" if found.errors and not found.candidates else "success",
                error="; ".join(found.errors)[:500] if found.errors else None,
                detail={"topic": topic, "candidates": len(found.candidates), "errors": found.errors},
            )

        graph = build_update_graph(
            "daily",
            ArticleNodes(env),
            discover=self._registry.discover_candidates,
            candidate_factor=self._candidate_factor,
            on_discovery=on_discovery,
        )
        return env, graph

    async def _finish_with_report(self, run: UpdateRun, status: str) -> None:
        ended_at = self._clock()
        async with self._pool.connection() as conn:
            report = await report_mod.build_report(conn, run.id, status=status, ended_at=ended_at)

        async def fetch(ids: Sequence[str]) -> dict[str, str]:
            async with self._pool.connection() as conn:
                return await fetch_document_excerpts(conn, ids)

        report = await generate_report_summary(self._llm, report, fetch)
        async with self._pool.connection() as conn:
            await report_mod.save_report(conn, report)
            await update_repo.finish_run(conn, run.id, status, ended_at=ended_at)
        self._bus.publish(EVENT_REPORT_READY, {"date": run.run_date.isoformat(), "status": status, "kind": "daily"})
        self._bus.publish(EVENT_UPDATE_STATUS, {"run_id": run.id, "kind": "daily", "status": status})

    async def _fail(self, run: UpdateRun, reason: str) -> None:
        try:
            async with self._pool.connection() as conn:
                await update_repo.finish_run(conn, run.id, "failed", failure_reason=reason)
        except Exception:  # noqa: BLE001 - 记录流转失败由调度器兜底
            logger.exception("无法把更新记录标记为失败")
            return
        now = self._clock()
        self._bus.publish(
            EVENT_UPDATE_FAILED, {"run_id": run.id, "kind": "daily", "reason": reason, "failed_at": now.isoformat()}
        )
        self._bus.publish(EVENT_UPDATE_STATUS, {"run_id": run.id, "kind": "daily", "status": "failed", "reason": reason})
