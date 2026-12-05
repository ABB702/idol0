"""检索管线：Retrieval_Agent 的可注入核心（任务 8.14；需求 4.8、8.1、8.3、8.7、9.7、10.5–10.7、19.6、21.16）。

串联 改写（可注入）→ ``assemble_queries`` → Hybrid_Retriever → rerank（15 秒超时）→ 阈值过滤
→ 取前 K → 父块回溯，输出 ``retrieval_status``（``ok`` / ``empty`` / ``failed``）、检索上下文
与各步骤的执行轨迹。

降级规则（设计 Property 20，管线本身不抛异常）：

- 改写失败 / 超时 / 全空：只用原始问题，轨迹标注"改写失败，仅使用原始问题"；
- 融合候选为空：跳过 rerank 与回溯，状态 ``empty``；
- 全部查询的全部路都未成功（失败或跳过）：状态 ``failed``，上下文为空；
- 嵌入模型未就绪：稠密路被 Hybrid_Retriever 跳过，只用 BM25（不改变状态）；
- rerank 失败 / 超过 15 秒 / 模型未就绪：跳过阈值过滤，用融合顺序前 K 个子块回溯；
- rerank 并过滤后无保留：状态 ``empty``；
- 知识库不可访问（取子块文本或取父块时数据库出错）：状态 ``failed``；
- 任意未预期的异常：状态 ``failed``。

``empty`` 与 ``failed`` 的上下文均为空。只有 ``asyncio.CancelledError`` 会向外传播
（对话图对检索整体施加 30 秒 ``wait_for``，取消后已完成的步骤已逐步落库）。

依赖全部通过构造参数注入：

- ``rewriter(query, history) -> RewriteResult``：见 :func:`app.agents.rewriter.rewrite_and_assemble`；
- ``retriever.retrieve(queries, top_n) -> HybridResult``：见 :class:`app.retrieval.hybrid.HybridRetriever`；
- ``reranker``：``score(query, texts)``（同步，管线负责放到线程并施加超时）；``None`` 等价于未就绪；
- ``fetch_children(ids) -> {id: content}`` 与 ``fetch_parents(ids) -> {child_id: ParentRecord}``：
  数据库访问；:func:`db_fetchers` 提供基于连接工厂的默认实现。
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import psycopg

from app.agents.history import Turn
from app.agents.rewriter import RewriteResult
from app.models.errors import ModelNotReady
from app.retrieval.backtrack import (
    DEFAULT_CONTEXT_CHAR_BUDGET,
    BacktrackResult,
    ParentRecord,
    backtrack_parents,
    fetch_parents_by_child_ids,
)
from app.retrieval.hybrid import HybridResult
from app.retrieval.query_assembly import QueryItem, assemble_queries
from app.retrieval.rerank_flow import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    MIN_TOP_K,
    Reranker,
    filter_by_threshold,
    rank_by_fusion,
    rerank_children,
    take_top_k,
)
from app.retrieval.types import ContextParent, FusedCandidate, RankedChild
from app.trace import TraceRecorder, describe_error

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_TOP_N",
    "RERANK_TIMEOUT_SECONDS",
    "STEP_BACKTRACK",
    "STEP_HYBRID",
    "STEP_RERANK",
    "STEP_REWRITE",
    "PipelineConfig",
    "RetrievalPipeline",
    "RetrievalResult",
    "RetrievalStatus",
    "db_fetchers",
    "fetch_child_contents",
]

RetrievalStatus = Literal["ok", "empty", "failed"]

RERANK_TIMEOUT_SECONDS = 15.0
DEFAULT_TOP_N = 20

STEP_REWRITE = "rewrite_query"
STEP_HYBRID = "hybrid_retrieve"
STEP_RERANK = "rerank"
STEP_BACKTRACK = "backtrack_parents"

REWRITE_DEGRADED_NOTE = "改写失败，仅使用原始问题"
SKIP_EMBEDDING_NOT_READY = "跳过（嵌入模型未就绪）"

# 步骤失败 / 跳过原因的统一用语
RERANK_NOT_READY = "rerank 模型未就绪"
KB_UNAVAILABLE = "知识库不可访问"


class Retriever(Protocol):
    async def retrieve(self, queries: Sequence[str], top_n: int) -> HybridResult: ...


Rewriter = Callable[[str, Sequence[Turn]], Awaitable[RewriteResult]]
FetchChildren = Callable[[Sequence[int]], Awaitable[Mapping[int, str]]]
FetchParents = Callable[[Sequence[int]], Awaitable[Mapping[int, ParentRecord]]]


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """一次检索的参数（来自设置：检索 N / K / 阈值与上下文字符预算）。"""

    top_n: int = DEFAULT_TOP_N
    top_k: int = DEFAULT_TOP_K
    rerank_threshold: float | None = None
    context_char_budget: int = DEFAULT_CONTEXT_CHAR_BUDGET
    rerank_timeout: float = RERANK_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if isinstance(self.top_n, bool) or not isinstance(self.top_n, int) or self.top_n < 1:
            raise ValueError(f"top_n 必须为正整数，收到 {self.top_n!r}")
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or not MIN_TOP_K <= self.top_k <= MAX_TOP_K
        ):
            raise ValueError(f"top_k 必须是 {MIN_TOP_K}–{MAX_TOP_K} 的整数，收到 {self.top_k!r}")
        if self.rerank_timeout <= 0:
            raise ValueError("rerank_timeout 必须为正数")


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """检索管线的输出（对应 ChatState 的 queries / candidates / ranked / parents / retrieval_status）。

    - ``rerank_mode``：``rerank`` 正常；``fusion_fallback`` 降级为融合顺序；``skipped`` 未执行（无候选或检索失败）；
    - ``failure``：状态为 ``failed`` 时的原因（已脱敏的简短文本）。
    """

    status: RetrievalStatus
    queries: tuple[QueryItem, ...]
    rewrite_degraded: bool = False
    rewrite_reason: str | None = None
    candidates: tuple[FusedCandidate, ...] = ()
    ranked: tuple[RankedChild, ...] = ()
    parents: tuple[ContextParent, ...] = ()
    rerank_mode: Literal["rerank", "fusion_fallback", "skipped"] = "skipped"
    rerank_failure: str | None = None
    dropped_parent_ids: tuple[str, ...] = ()
    failure: str | None = None
    steps: tuple[str, ...] = field(default=())  # 已记录的步骤名，便于断言


# --------------------------------------------------------------------------- 默认的数据库读取


async def fetch_child_contents(
    conn: psycopg.AsyncConnection[Any], child_ids: Iterable[int]
) -> dict[int, str]:
    """按标识批量取子块文本（含前置重叠）；库中不存在的标识不出现在结果里。"""
    ids = sorted(set(child_ids))
    if not ids:
        return {}
    cur = await conn.execute("SELECT id, content FROM child_chunks WHERE id = ANY(%s::bigint[])", (ids,))
    return {int(row[0]): row[1] for row in await cur.fetchall()}


def db_fetchers(
    connection_factory: Callable[[], AbstractAsyncContextManager[psycopg.AsyncConnection[Any]]],
) -> tuple[FetchChildren, FetchParents]:
    """基于连接工厂（通常是 ``pool.connection``）构造 ``(fetch_children, fetch_parents)``。"""

    async def fetch_children(ids: Sequence[int]) -> dict[int, str]:
        async with connection_factory() as conn:
            return await fetch_child_contents(conn, ids)

    async def fetch_parents(ids: Sequence[int]) -> dict[int, ParentRecord]:
        async with connection_factory() as conn:
            return await fetch_parents_by_child_ids(conn, ids)

    return fetch_children, fetch_parents


# --------------------------------------------------------------------------- 管线


class _Timer:
    def __init__(self) -> None:
        self._t0 = time.perf_counter()

    @property
    def ms(self) -> int:
        return int((time.perf_counter() - self._t0) * 1000)


class RetrievalPipeline:
    """检索管线。无状态（每次 :meth:`run` 互相独立），可在多个并发请求间共享。"""

    def __init__(
        self,
        *,
        rewriter: Rewriter,
        retriever: Retriever,
        reranker: Reranker | None,
        fetch_children: FetchChildren,
        fetch_parents: FetchParents,
    ) -> None:
        self._rewriter = rewriter
        self._retriever = retriever
        self._reranker = reranker
        self._fetch_children = fetch_children
        self._fetch_parents = fetch_parents

    async def run(
        self,
        query: str,
        history: Sequence[Turn] = (),
        config: PipelineConfig | None = None,
        recorder: TraceRecorder | None = None,
    ) -> RetrievalResult:
        """执行一次检索。不抛出业务异常；仅取消（``CancelledError``）向外传播。"""
        cfg = config or PipelineConfig()
        rec = recorder or TraceRecorder(None, "chat", uuid.uuid4())
        state = _RunState(query=query, queries=tuple(assemble_queries(query, None)))
        try:
            await self._run(query, history, cfg, rec, state)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 管线对外是全函数
            logger.error("检索管线出现未预期的错误：%s", describe_error(exc))
            state.status = "failed"
            state.failure = describe_error(exc)
            state.parents = ()
        return state.to_result()

    # -- 主流程 ----------------------------------------------------------- #

    async def _run(
        self,
        query: str,
        history: Sequence[Turn],
        cfg: PipelineConfig,
        rec: TraceRecorder,
        state: _RunState,
    ) -> None:
        await self._rewrite(query, history, rec, state)

        hybrid = await self._hybrid(cfg, rec, state)
        if hybrid is None:  # 全部检索路未成功，或取子块文本失败
            await rec.skip(STEP_RERANK, detail={"reason": KB_UNAVAILABLE if state.failure else "无候选"})
            await rec.skip(STEP_BACKTRACK, detail={"reason": "检索失败"})
            state.steps += (STEP_RERANK, STEP_BACKTRACK)
            return
        if not state.candidates:
            state.status = "empty"
            await rec.skip(STEP_RERANK, detail={"reason": "融合候选为空"})
            await rec.skip(STEP_BACKTRACK, detail={"reason": "融合候选为空"})
            state.steps += (STEP_RERANK, STEP_BACKTRACK)
            return

        await self._rerank(query, cfg, rec, state)
        await self._backtrack(cfg, rec, state)

    # -- 步骤 1：改写 ----------------------------------------------------- #

    async def _rewrite(
        self, query: str, history: Sequence[Turn], rec: TraceRecorder, state: _RunState
    ) -> None:
        timer = _Timer()
        degraded, reason = False, None
        queries: list[QueryItem]
        try:
            result = await self._rewriter(query, history)
            rewrites = [q.text for q in result.queries if q.kind == "rewrite"]
            queries = assemble_queries(query, rewrites)  # 保证第 1 条是未经修改的原始问题
            degraded = bool(result.degraded)
            reason = result.reason if degraded else None
            detail_note = result.detail
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 改写失败只降级，不影响检索
            queries = assemble_queries(query, None)
            degraded, reason, detail_note = True, "llm_error", describe_error(exc)
            logger.warning("查询改写出现未预期的错误，仅使用原始问题：%s", detail_note)

        state.queries = tuple(queries)
        state.rewrite_degraded = degraded
        state.rewrite_reason = reason
        detail: dict[str, Any] = {
            "queries": [{"text": q.text, "kind": q.kind} for q in queries],
            "degraded": degraded,
        }
        if degraded:
            detail["note"] = REWRITE_DEGRADED_NOTE
            detail["reason"] = reason
            await rec.record(
                STEP_REWRITE,
                "failed",
                duration_ms=timer.ms,
                error=f"{REWRITE_DEGRADED_NOTE}（{reason}）",
                detail={**detail, "detail": detail_note},
            )
        else:
            await rec.record(STEP_REWRITE, "success", duration_ms=timer.ms, detail=detail)
        state.steps += (STEP_REWRITE,)

    # -- 步骤 2：混合检索 ------------------------------------------------- #

    async def _hybrid(
        self, cfg: PipelineConfig, rec: TraceRecorder, state: _RunState
    ) -> HybridResult | None:
        """返回检索结果；``None`` 表示已判 ``failed``（状态与原因已写入 ``state``）。"""
        timer = _Timer()
        texts = [q.text for q in state.queries]
        try:
            hybrid = await self._retriever.retrieve(texts, cfg.top_n)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            return await self._fail_hybrid(rec, state, timer, f"检索失败：{describe_error(exc)}")

        routes_detail = [
            {
                "query_index": r.query_index,
                "route": r.route,
                "status": r.status,
                "count": len(r.ids),
                "reason": r.reason,
                "elapsed_ms": r.elapsed_ms,
            }
            for r in hybrid.routes
        ]
        if hybrid.all_failed:
            failed = hybrid.failed
            reason = "所有检索查询的所有检索路均未成功" + (
                f"：{failed[0].reason}" if failed and failed[0].reason else ""
            )
            return await self._fail_hybrid(rec, state, timer, reason, routes_detail)

        # 取融合候选的子块文本（rerank 的待打分文本）
        try:
            # 没有融合候选时无需访问知识库（状态为 empty，而不是 failed）
            contents = await self._fetch_children([f.id for f in hybrid.fused]) if hybrid.fused else {}
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            return await self._fail_hybrid(
                rec, state, timer, f"{KB_UNAVAILABLE}：{describe_error(exc)}", routes_detail
            )
        # 子块在检索后被删除（文档重建 / 删除）时没有文本，直接丢弃
        state.candidates = tuple(
            FusedCandidate.from_fused(f, contents[f.id]) for f in hybrid.fused if f.id in contents
        )
        skipped = [r for r in hybrid.routes if r.status == "skipped"]
        detail: dict[str, Any] = {
            "routes": routes_detail,
            "candidates": len(state.candidates),
            "dense_skipped": SKIP_EMBEDDING_NOT_READY if skipped else None,
        }
        await rec.record(STEP_HYBRID, "success", duration_ms=timer.ms, detail=detail)
        state.steps += (STEP_HYBRID,)
        return hybrid

    async def _fail_hybrid(
        self,
        rec: TraceRecorder,
        state: _RunState,
        timer: _Timer,
        reason: str,
        routes_detail: list[dict[str, Any]] | None = None,
    ) -> None:
        state.status = "failed"
        state.failure = reason
        state.candidates = ()
        await rec.record(
            STEP_HYBRID,
            "failed",
            duration_ms=timer.ms,
            error=reason,
            detail={"routes": routes_detail or []},
        )
        state.steps += (STEP_HYBRID,)
        return None

    # -- 步骤 3：rerank --------------------------------------------------- #

    async def _rerank(self, query: str, cfg: PipelineConfig, rec: TraceRecorder, state: _RunState) -> None:
        timer = _Timer()
        candidates = state.candidates
        failure: str | None = None
        not_ready = False
        ranked_all: list[RankedChild] = []

        if self._reranker is None:
            failure, not_ready = RERANK_NOT_READY, True
        else:
            reranker = self._reranker
            try:
                ranked_all = await asyncio.wait_for(
                    asyncio.to_thread(rerank_children, query, candidates, reranker),
                    cfg.rerank_timeout,
                )
            except asyncio.CancelledError:
                raise
            except TimeoutError:
                failure = f"rerank 超时（{cfg.rerank_timeout:g} 秒）"
            except ModelNotReady:
                failure, not_ready = RERANK_NOT_READY, True
            except Exception as exc:  # noqa: BLE001
                failure = f"rerank 失败：{describe_error(exc)}"

        if failure is None:
            kept = take_top_k(filter_by_threshold(ranked_all, cfg.rerank_threshold), cfg.top_k)
            state.ranked = tuple(kept)
            state.rerank_mode = "rerank"
            detail = {
                "threshold": cfg.rerank_threshold,
                "top_k": cfg.top_k,
                "scored": [self._child_detail(r) for r in ranked_all],
                "kept": [r.id for r in kept],
            }
            await rec.record(STEP_RERANK, "success", duration_ms=timer.ms, detail=detail)
        else:
            # 降级：跳过阈值过滤，融合顺序前 K 个子块（需求 10.5、21.16）
            state.ranked = tuple(rank_by_fusion(candidates, cfg.top_k))
            state.rerank_mode = "fusion_fallback"
            state.rerank_failure = failure
            logger.warning("rerank 降级为融合顺序：%s", failure)
            detail = {
                "fallback": "融合顺序前 K 个子块",
                "top_k": cfg.top_k,
                "kept": [r.id for r in state.ranked],
            }
            if not_ready:
                await rec.record(STEP_RERANK, "skipped", detail={**detail, "reason": failure})
            else:
                await rec.record(STEP_RERANK, "failed", duration_ms=timer.ms, error=failure, detail=detail)
        state.steps += (STEP_RERANK,)

    @staticmethod
    def _child_detail(r: RankedChild) -> dict[str, Any]:
        return {
            "id": r.id,
            "score": round(r.score, 2),
            "routes": sorted({route for _, route in r.hits}),
            "queries": sorted({q for q, _ in r.hits}),
        }

    # -- 步骤 4：父块回溯 ------------------------------------------------- #

    async def _backtrack(self, cfg: PipelineConfig, rec: TraceRecorder, state: _RunState) -> None:
        timer = _Timer()
        if not state.ranked:  # 阈值过滤后无保留
            state.status = "empty"
            await rec.record(
                STEP_BACKTRACK, "success", duration_ms=timer.ms, detail={"parents": [], "reason": "rerank 后无保留"}
            )
            state.steps += (STEP_BACKTRACK,)
            return
        try:
            parent_of = await self._fetch_parents([c.id for c in state.ranked])
            result: BacktrackResult = backtrack_parents(
                state.ranked, parent_of, context_char_budget=cfg.context_char_budget
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            reason = f"{KB_UNAVAILABLE}：{describe_error(exc)}"
            state.status = "failed"
            state.failure = reason
            state.parents = ()
            await rec.record(STEP_BACKTRACK, "failed", duration_ms=timer.ms, error=reason)
            state.steps += (STEP_BACKTRACK,)
            return

        state.parents = result.parents
        state.dropped_parent_ids = result.dropped_parent_ids
        state.status = "ok" if result.parents else "empty"
        detail: dict[str, Any] = {
            "parents": [
                {
                    "number": p.number,
                    "title": p.title,
                    "url": p.url,
                    "best_score": round(p.best_score, 2),
                    "hit_child_ids": list(p.hit_child_ids),
                }
                for p in result.parents
            ],
            "dropped_parent_ids": list(result.dropped_parent_ids),
            "missing_child_ids": list(result.missing_child_ids),
            "context_char_budget": cfg.context_char_budget,
        }
        await rec.record(STEP_BACKTRACK, "success", duration_ms=timer.ms, detail=detail)
        state.steps += (STEP_BACKTRACK,)


@dataclass(slots=True)
class _RunState:
    """一次运行的可变中间状态（每次 ``run`` 新建，不跨请求共享）。"""

    query: str
    queries: tuple[QueryItem, ...]
    status: RetrievalStatus = "empty"
    rewrite_degraded: bool = False
    rewrite_reason: str | None = None
    candidates: tuple[FusedCandidate, ...] = ()
    ranked: tuple[RankedChild, ...] = ()
    parents: tuple[ContextParent, ...] = ()
    rerank_mode: Literal["rerank", "fusion_fallback", "skipped"] = "skipped"
    rerank_failure: str | None = None
    dropped_parent_ids: tuple[str, ...] = ()
    failure: str | None = None
    steps: tuple[str, ...] = ()

    def to_result(self) -> RetrievalResult:
        failed = self.status == "failed"
        return RetrievalResult(
            status=self.status,
            queries=self.queries,
            rewrite_degraded=self.rewrite_degraded,
            rewrite_reason=self.rewrite_reason,
            candidates=self.candidates,
            ranked=self.ranked,
            parents=() if failed or self.status == "empty" else self.parents,
            rerank_mode=self.rerank_mode,
            rerank_failure=self.rerank_failure,
            dropped_parent_ids=self.dropped_parent_ids,
            failure=self.failure,
            steps=self.steps,
        )
