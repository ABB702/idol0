"""稠密检索（app.retrieval.dense）测试：ef_search 取值、应用侧稳定排序、真实 HNSW 查询。

**Validates: Requirements 9.1**
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import psycopg
import pytest
from hypothesis import given, strategies as st

from app.content.chunk_types import ChildChunkPlan, ChunkPlan, ParentChunkPlan
from app.db.kb_repo import INITIAL_BATCH, NewDocument, ingest_document
from app.retrieval.dense import DenseHit, dense_search, ef_search_for, sort_dense_hits
from tests.integration.db_support import rollback_scope


def _unit(*pairs: tuple[int, float]) -> list[float]:
    """稀疏构造 1024 维向量并 L2 归一化。"""
    v = [0.0] * 1024
    for idx, val in pairs:
        v[idx] = val
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def _doc(url: str, vectors: list[list[float]]) -> NewDocument:
    children = tuple(
        ChildChunkPlan(seq=i + 1, content=f"块{i}", start=i * 2, end=i * 2 + 2) for i in range(len(vectors))
    )
    content = "".join(c.content for c in children)
    plan = ChunkPlan(
        parents=(ParentChunkPlan(seq=1, content=content, start=0, end=len(content), children=children),)
    )
    return NewDocument(
        source_url=url,
        source_site="example.com",
        topic="前端",
        ingest_batch=INITIAL_BATCH,
        crawled_at=datetime(2025, 1, 2, tzinfo=timezone.utc),
        content_hash="a" * 64,
        simhash=1,
        markdown=plan.full_text(),
        plan=plan,
        embeddings=vectors,
    )


# --- 纯函数 ---


@pytest.mark.parametrize("n,expected", [(1, 40), (20, 40), (21, 42), (100, 200)])
def test_ef_search_is_max_of_floor_and_double_n(n: int, expected: int) -> None:
    assert ef_search_for(n) == expected


# Feature: knowledge-agent-app, 稠密路应用侧排序（任务 8.7）
@given(
    st.lists(
        st.tuples(st.integers(1, 50), st.sampled_from([1.0, 0.5, 0.0, -0.25, float("nan")])),
        unique_by=lambda t: t[0],
        max_size=30,
    ),
    st.randoms(use_true_random=False),
)
def test_sort_is_by_neg_sim_then_id_regardless_of_input_order(pairs, rnd) -> None:
    hits = [DenseHit(i, s) for i, s in pairs]
    shuffled = hits[:]
    rnd.shuffle(shuffled)
    out = sort_dense_hits(shuffled)
    assert out == sort_dense_hits(hits)
    assert sorted(h.id for h in out) == sorted(h.id for h in hits)
    keys = [(-math.inf if math.isnan(h.sim) else h.sim, h.id) for h in out]
    assert all((-a[0], a[1]) <= (-b[0], b[1]) for a, b in zip(keys, keys[1:]))


# --- 真实数据库 ---


async def test_returns_top_n_by_cosine_with_id_tiebreak(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        q = _unit((0, 1.0))
        a, b = _unit((0, 1.0)), _unit((0, 1.0))  # 与查询相同，sim 相同 -> 按 id 升序
        c = _unit((0, 1.0), (1, 1.0))
        d = _unit((1, 1.0))  # 正交
        await ingest_document(db_conn, _doc("https://example.com/dense", [d, c, a, b]))
        cur = await db_conn.execute("SELECT id, seq FROM child_chunks ORDER BY seq")
        ids = {seq: cid for cid, seq in await cur.fetchall()}

        hits = await dense_search(db_conn, q, 3)
        assert [h.id for h in hits] == [ids[3], ids[4], ids[2]]
        assert hits[0].sim == pytest.approx(1.0, abs=1e-6) and hits[0].sim == hits[1].sim
        assert hits[2].sim == pytest.approx(1 / math.sqrt(2), abs=1e-6)

        # 匹配不足 N 条返回全部；n<=0 返回空
        assert len(await dense_search(db_conn, q, 100)) == 4
        assert await dense_search(db_conn, q, 0) == []


async def test_empty_knowledge_base_returns_empty_list(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        await db_conn.execute("DELETE FROM documents")
        assert await dense_search(db_conn, _unit((0, 1.0)), 5) == []


async def test_invalid_vector_raises_value_error(db_conn: psycopg.AsyncConnection) -> None:
    with pytest.raises(ValueError):
        await dense_search(db_conn, [0.1] * 10, 5)
    with pytest.raises(ValueError):
        await dense_search(db_conn, [float("nan")] * 1024, 5)
