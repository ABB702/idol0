"""Hybrid_Retriever：对每条检索查询并发执行 BM25 与稠密两路，再用 RRF 融合。

对应需求 9.1、9.3、9.6、9.9、21.15 与设计 6.2–6.4：

- 每条查询、每条检索路是一个独立任务，全部并发执行，每路独立 10 秒超时；
- 稠密路包含查询向量生成。嵌入模型未就绪（``ModelNotReady``）时该路"跳过"，轨迹标注
  "跳过（嵌入模型未就绪）"，不算失败，也不进入融合输入；
- 路失败 / 超时（含 pg_jieba 不可用导致的 ``Bm25Unavailable``）：写 WARNING 失败日志
  （检索路、查询、原因、耗时），并从融合输入中移除；
- 成功的路（含返回空列表的路）全部交给 ``rrf_fuse``；
- 每一路各取一条数据库连接（``connection_factory``，通常是连接池的 ``pool.connection``），
  避免多路在同一条连接上交错；
- ``retrieve`` 不抛出路级异常；只有取消（``CancelledError``）与参数非法会向上传播。
  是否"全部失败"由 :attr:`HybridResult.all_failed` 给出，供检索管线判 ``failed``。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import psycopg

from app.models.errors import ModelNotReady
from app.retrieval.bm25 import Bm25Hit, Bm25Unavailable, bm25_search
from app.retrieval.dense import DenseHit, dense_search
from app.retrieval.rrf import DEFAULT_RRF_K, Fused, rrf_fuse

logger = logging.getLogger(__name__)

__all__ = [
    "ROUTE_BM25",
    "ROUTE_DENSE",
    "ROUTE_TIMEOUT_SECONDS",
    "SKIP_EMBEDDING_NOT_READY",
    "ConnectionFactory",
    "HybridResult",
    "HybridRetriever",
    "QueryEmbedder",
    "RouteOutcome",
]

ROUTE_BM25 = "bm25"
ROUTE_DENSE = "dense"
ROUTE_TIMEOUT_SECONDS = 10.0
SKIP_EMBEDDING_NOT_READY = "跳过（嵌入模型未就绪）"

RouteStatus = Literal["ok", "failed", "skipped"]

ConnectionFactory = Callable[[], AbstractAsyncContextManager[psycopg.AsyncConnection[Any]]]
Bm25Fn = Callable[[psycopg.AsyncConnection[Any], str, int], Awaitable[Sequence[Bm25Hit]]]
DenseFn = Callable[[psycopg.AsyncConnection[Any], Sequence[float], int], Awaitable[Sequence[DenseHit]]]


class QueryEmbedder(Protocol):
    """查询向量生成器协议（``EmbeddingClient`` 满足它）：未就绪时 ``encode`` 抛 ``ModelNotReady``。"""

    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True, slots=True)
class RouteOutcome:
    """一条检索路在一条查询上的执行结果（供轨迹与日志展示）。

    - ``status``：``ok`` 成功（``ids`` 可为空）；``failed`` 失败 / 超时；``skipped`` 被跳过（嵌入模型未就绪）；
    - ``ids``：成功时按相关度降序的 Child_Chunk 标识；
    - ``reason``：失败原因或跳过说明，成功时为 ``None``；
    - ``elapsed_ms``：该路耗时（毫秒）。
    """

    query_index: int
    route: str
    status: RouteStatus
    ids: tuple[int, ...] = ()
    reason: str | None = None
    elapsed_ms: int = 0


@dataclass(frozen=True, slots=True)
class HybridResult:
    """Hybrid_Retriever 的输出：融合候选与每一路的执行结果。"""

    fused: list[Fused]
    routes: tuple[RouteOutcome, ...]

    @property
    def succeeded(self) -> tuple[RouteOutcome, ...]:
        return tuple(r for r in self.routes if r.status == "ok")

    @property
    def failed(self) -> tuple[RouteOutcome, ...]:
        return tuple(r for r in self.routes if r.status == "failed")

    @property
    def all_failed(self) -> bool:
        """有检索路被执行，但没有任何一路成功（失败或跳过）；空查询列表不算失败。"""
        return bool(self.routes) and not self.succeeded


def _describe(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


class HybridRetriever:
    """并发执行 BM25 与稠密两路并用 RRF 融合。

    参数：
        connection_factory: 无参可调用，返回异步上下文管理器并产出一条数据库连接
            （如 ``pool.connection``）；每一路各取一条。
        embedder: 查询向量生成器；``None`` 等价于嵌入模型未就绪。
        timeout: 每路超时秒数，默认 10。
        rrf_k: RRF 平滑常数，默认 60。
        bm25_fn / dense_fn: 可注入的检索函数（默认 ``bm25_search`` / ``dense_search``），测试用。
    """

    def __init__(
        self,
        connection_factory: ConnectionFactory,
        embedder: QueryEmbedder | None,
        *,
        timeout: float = ROUTE_TIMEOUT_SECONDS,
        rrf_k: int = DEFAULT_RRF_K,
        bm25_fn: Bm25Fn = bm25_search,
        dense_fn: DenseFn = dense_search,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout 必须为正数")
        self._connect = connection_factory
        self._embedder = embedder
        self._timeout = timeout
        self._rrf_k = rrf_k
        self._bm25_fn = bm25_fn
        self._dense_fn = dense_fn

    async def retrieve(self, queries: Sequence[str], top_n: int) -> HybridResult:
        """对 ``queries``（第 0 条为原始问题）并发检索并融合；每路召回前 ``top_n`` 条。"""
        if top_n < 1:
            raise ValueError(f"top_n 必须为正整数，收到 {top_n!r}")
        tasks = [
            self._run_route(index, route, query, top_n)
            for index, query in enumerate(queries)
            for route in (ROUTE_BM25, ROUTE_DENSE)
        ]
        outcomes = tuple(await asyncio.gather(*tasks))
        lists = {(o.query_index, o.route): o.ids for o in outcomes if o.status == "ok"}
        return HybridResult(fused=rrf_fuse(lists, self._rrf_k), routes=outcomes)

    # -- 单路 ------------------------------------------------------------- #

    async def _run_route(self, index: int, route: str, query: str, top_n: int) -> RouteOutcome:
        started = time.monotonic()

        def elapsed_ms() -> int:
            return int((time.monotonic() - started) * 1000)

        try:
            body = self._bm25(query, top_n) if route == ROUTE_BM25 else self._dense(query, top_n)
            ids = await asyncio.wait_for(body, self._timeout)
        except ModelNotReady:
            logger.info("检索路跳过：路=%s，查询=%r，原因=嵌入模型未就绪", route, query)
            return RouteOutcome(index, route, "skipped", reason=SKIP_EMBEDDING_NOT_READY,
                                elapsed_ms=elapsed_ms())
        except TimeoutError:
            reason = f"超时（{self._timeout:g} 秒）"
        except Bm25Unavailable as exc:
            reason = f"pg_jieba 不可用：{exc.reason}"
        except Exception as exc:  # noqa: BLE001 - 单路失败必须被隔离，由另一路继续
            reason = _describe(exc)
        else:
            return RouteOutcome(index, route, "ok", ids=ids, elapsed_ms=elapsed_ms())

        cost = elapsed_ms()
        logger.warning("检索路失败：路=%s，查询=%r，原因=%s，耗时=%d ms", route, query, reason, cost)
        return RouteOutcome(index, route, "failed", reason=reason, elapsed_ms=cost)

    async def _bm25(self, query: str, top_n: int) -> tuple[int, ...]:
        async with self._connect() as conn:
            hits = await self._bm25_fn(conn, query, top_n)
        return tuple(h.id for h in hits)

    async def _dense(self, query: str, top_n: int) -> tuple[int, ...]:
        # 查询向量生成属于稠密路：未就绪抛 ModelNotReady，其余异常按本路失败处理
        embedder = self._embedder
        if embedder is None:
            raise ModelNotReady("bge-m3")
        vectors = await asyncio.to_thread(embedder.encode, [query])
        if len(vectors) != 1:
            raise ValueError(f"嵌入模型应返回 1 条向量，实际 {len(vectors)} 条")
        async with self._connect() as conn:
            hits = await self._dense_fn(conn, vectors[0], top_n)
        return tuple(h.id for h in hits)
