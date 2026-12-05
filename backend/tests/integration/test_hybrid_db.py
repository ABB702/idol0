"""Hybrid_Retriever 数据库集成测试：真实 BM25（pg_jieba）与真实 HNSW 稠密检索，嵌入用假实现。

**Validates: Requirements 9.1, 9.3, 9.6, 21.15**
"""
from __future__ import annotations

from psycopg_pool import AsyncConnectionPool

from app.models.errors import ModelNotReady
from app.retrieval.hybrid import ROUTE_BM25, ROUTE_DENSE, SKIP_EMBEDDING_NOT_READY, HybridRetriever
from tests.integration.test_bm25 import _ingest, _vec


class _FixedEmbedder:
    """所有查询都返回同一个向量；``None`` 表示模型未就绪。"""

    def __init__(self, vector: list[float] | None) -> None:
        self._vector = vector

    def encode(self, texts):
        if self._vector is None:
            raise ModelNotReady("bge-m3")
        return [self._vector for _ in texts]


async def _seed(pool: AsyncConnectionPool) -> list[int]:
    async with pool.connection() as conn:
        # 块 0 只能被 BM25 命中“数据库”；块 1 的向量与 _vec(1) 完全一致
        return await _ingest(conn, "https://example.com/hybrid", ["数据库 连接池 配置", "缓存 策略 说明", "无关的烹饪内容"])


async def test_both_routes_contribute_to_fusion(db_pool: AsyncConnectionPool) -> None:
    ids = await _seed(db_pool)
    retriever = HybridRetriever(db_pool.connection, _FixedEmbedder(_vec(1)))
    result = await retriever.retrieve(["数据库"], 3)

    assert {(r.route, r.status) for r in result.routes} == {(ROUTE_BM25, "ok"), (ROUTE_DENSE, "ok")}
    by_route = {r.route: r.ids for r in result.routes}
    assert by_route[ROUTE_BM25] == (ids[0],)
    assert by_route[ROUTE_DENSE][0] == ids[1]
    assert {f.id for f in result.fused} == set(by_route[ROUTE_BM25]) | set(by_route[ROUTE_DENSE])
    chunk0 = next(f for f in result.fused if f.id == ids[0])
    assert ROUTE_BM25 in chunk0.routes


async def test_embedding_not_ready_runs_bm25_only(db_pool: AsyncConnectionPool) -> None:
    ids = await _seed(db_pool)
    result = await HybridRetriever(db_pool.connection, _FixedEmbedder(None)).retrieve(["数据库"], 3)

    assert [f.id for f in result.fused] == [ids[0]]
    dense = next(r for r in result.routes if r.route == ROUTE_DENSE)
    assert (dense.status, dense.reason) == ("skipped", SKIP_EMBEDDING_NOT_READY)
    assert not result.all_failed
