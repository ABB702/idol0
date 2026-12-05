"""稠密检索（pgvector HNSW，余弦距离）。

对应需求 9.1 与设计 6.3：
- 查询向量由调用方经 ``Embedding_Client`` 生成（1024 维、已 L2 归一化），本模块不调用嵌入模型；
- 事务内 ``SET LOCAL hnsw.ef_search = max(40, 2N)``，按余弦距离升序取前 N；
- SQL 只按距离排序（追加第二排序键会妨碍 HNSW 索引扫描），同分的次级排序在应用侧按
  ``(-sim, id)`` 完成，使稠密路的排名对同一份数据库返回结果是确定的；
- 知识库为空或候选不足 N 条时返回全部命中，不视为失败；数据库错误原样抛出，由管线按"单路失败"降级。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import psycopg

from app.db.kb_repo import _vector_literal

__all__ = ["EF_SEARCH_FLOOR", "DenseHit", "ef_search_for", "sort_dense_hits", "dense_search"]

EF_SEARCH_FLOOR = 40


@dataclass(frozen=True, slots=True)
class DenseHit:
    """一条稠密命中：``id`` 为 Child_Chunk 标识，``sim`` 为余弦相似度（1 - 余弦距离）。"""

    id: int
    sim: float


def ef_search_for(n: int) -> int:
    """``hnsw.ef_search`` 取 ``max(40, 2N)``。"""
    return max(EF_SEARCH_FLOOR, 2 * n)


def sort_dense_hits(hits: Sequence[DenseHit]) -> list[DenseHit]:
    """按 ``(-sim, id)`` 稳定排序；``NaN``（如零向量查询）视为最低相似度。"""

    def key(h: DenseHit) -> tuple[float, int]:
        sim = -math.inf if math.isnan(h.sim) else h.sim
        return (-sim, h.id)

    return sorted(hits, key=key)


async def dense_search(
    conn: psycopg.AsyncConnection[Any],
    query_vector: Sequence[float],
    n: int,
) -> list[DenseHit]:
    """按余弦距离取前 ``n`` 个 Child_Chunk，返回按 ``(-sim, id)`` 排序的命中列表。

    参数：
        conn: 异步连接；``SET LOCAL`` 在 ``conn.transaction()`` 内执行（连接已在事务内时退化为
            SAVEPOINT），因此 ``ef_search`` 的修改不会泄漏到连接上的其他语句。
        query_vector: 1024 维有限浮点向量（已归一化）；维度或数值非法抛 ``ValueError``。
        n: 召回条数，``n <= 0`` 返回空列表。
    """
    literal = _vector_literal(query_vector)
    if n <= 0:
        return []
    ef_search = ef_search_for(n)
    async with conn.transaction():
        # SET LOCAL 不支持绑定参数；ef_search 是本函数算出的 int，直接内联是安全的
        await conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")  # type: ignore[arg-type]
        cur = await conn.execute(
            "SELECT id, 1 - (embedding <=> %s::vector) AS sim"
            " FROM child_chunks"
            " ORDER BY embedding <=> %s::vector"
            " LIMIT %s",
            (literal, literal, n),
        )
        rows = await cur.fetchall()
    return sort_dense_hits([DenseHit(id=int(r[0]), sim=float(r[1])) for r in rows])
