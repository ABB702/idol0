"""BM25 检索（app.retrieval.bm25）集成测试：中文词、标识符、排序与同分、截断、空词项、pg_jieba 不可用。

**Validates: Requirements 9.1, 9.2**
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import psycopg
import pytest

from app.content.chunk_types import ChildChunkPlan, ChunkPlan, ParentChunkPlan
from app.db.kb_repo import INITIAL_BATCH, NewDocument, ingest_document
from app.retrieval.bm25 import Bm25Unavailable, bm25_search
from tests.integration.db_support import rollback_scope


def _vec(i: int) -> list[float]:
    v = [0.0] * 1024
    v[i % 1024] = 1.0
    return v


async def _ingest(conn: psycopg.AsyncConnection, url: str, contents: list[str]) -> list[int]:
    """每个 content 作为一个 Child_Chunk 写入同一 Parent，返回按序号排列的 Child 标识。"""
    children = []
    pos = 0
    for seq, content in enumerate(contents, start=1):
        children.append(ChildChunkPlan(seq=seq, content=content, start=pos, end=pos + len(content)))
        pos += len(content)
    parent = ParentChunkPlan(seq=1, content="".join(contents), start=0, end=pos, children=tuple(children))
    plan = ChunkPlan(parents=(parent,))
    result = await ingest_document(
        conn,
        NewDocument(
            source_url=url,
            source_site="example.com",
            topic="前端",
            ingest_batch=INITIAL_BATCH,
            crawled_at=datetime(2025, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            content_hash="a" * 64,
            simhash=1,
            markdown=plan.full_text(),
            plan=plan,
            embeddings=[_vec(i) for i in range(len(contents))],
        ),
    )
    cur = await conn.execute(
        "SELECT id FROM child_chunks WHERE document_id = %s ORDER BY seq", (result.document_id,)
    )
    return [row[0] for row in await cur.fetchall()]


async def test_chinese_term_recall_and_scores_descending(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        ids = await _ingest(
            db_conn,
            "https://example.com/zh",
            ["数据库 数据库 数据库 连接池", "数据库 连接池 配置 说明 文档 补充 内容", "完全无关的烹饪菜谱", "另一个无关的段落"],
        )
        hits = await bm25_search(db_conn, "数据库", 10)
        assert [h.id for h in hits] == [ids[0], ids[1]]
        assert hits[0].score > hits[1].score > 0


async def test_identifier_exact_match_case_insensitive(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        ids = await _ingest(
            db_conn,
            "https://example.com/id",
            ["使用 v-model 指令双向绑定", "model 与 v 分开出现", "use_state 与 defineProps 示例", "无关内容"],
        )
        by_lower = await bm25_search(db_conn, "v-model", 10)
        by_upper = await bm25_search(db_conn, "V-Model", 10)
        assert [h.id for h in by_lower] == [ids[0]]  # 不会被拆成 v / model 误召回第二块
        assert by_upper == by_lower
        assert [h.id for h in await bm25_search(db_conn, "use_state", 10)] == [ids[2]]


async def test_ties_break_by_id_and_limit_truncates(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        ids = await _ingest(db_conn, "https://example.com/tie", ["缓存 策略"] * 4 + ["无关 内容 其他"])
        hits = await bm25_search(db_conn, "缓存", 10)
        assert [h.id for h in hits] == ids[:4]
        assert len({h.score for h in hits}) == 1
        assert [h.id for h in await bm25_search(db_conn, "缓存", 2)] == ids[:2]
        assert await bm25_search(db_conn, "缓存", 0) == []


async def test_score_matches_formula(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        ids = await _ingest(db_conn, "https://example.com/f", ["缓存 缓存 策略", "缓存 其他 内容 说明", "无关 文字"])
        k1, b = 1.5, 0.6
        hits = await bm25_search(db_conn, "缓存", 10, k1=k1, b=b)
        cur = await db_conn.execute(
            "SELECT c.id, c.doc_len, (SELECT cardinality(u.positions) FROM unnest(c.tsv) u WHERE u.lexeme = '缓存')"
            " FROM child_chunks c WHERE c.id = ANY(%s)",
            (ids,),
        )
        rows = {r[0]: (r[1], r[2]) for r in await cur.fetchall()}
        cur = await db_conn.execute(
            "SELECT (SELECT df FROM bm25_term_stats WHERE term = '缓存'), n_docs, total_len FROM bm25_corpus_stats"
        )
        df, n_docs, total_len = await cur.fetchone()  # type: ignore[misc]
        avgdl = total_len / n_docs
        idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        for hit in hits:
            dl, tf = rows[hit.id]
            expected = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
            assert hit.score == pytest.approx(expected, rel=1e-9)


async def test_blank_query_returns_empty_list(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        await _ingest(db_conn, "https://example.com/e", ["缓存 策略"])
        assert await bm25_search(db_conn, "", 10) == []
        assert await bm25_search(db_conn, "   \n", 10) == []
        assert await bm25_search(db_conn, "完全不存在的词项xyz", 10) == []


async def test_invalid_parameters_rejected(db_conn: psycopg.AsyncConnection) -> None:
    with pytest.raises(ValueError):
        await bm25_search(db_conn, "缓存", 10, b=1.5)
    with pytest.raises(ValueError):
        await bm25_search(db_conn, "缓存", 10, k1=-1.0)


async def test_pg_jieba_unavailable_raises_and_connection_stays_usable(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        # 事务内改名使 jiebacfg 配置“消失”，等价于 pg_jieba 不可用；回滚后恢复
        await db_conn.execute("ALTER TEXT SEARCH CONFIGURATION jiebacfg RENAME TO jiebacfg_hidden")
        with pytest.raises(Bm25Unavailable):
            await bm25_search(db_conn, "缓存", 10)
        cur = await db_conn.execute("SELECT 1")  # 事务未被中止
        assert await cur.fetchone() == (1,)
