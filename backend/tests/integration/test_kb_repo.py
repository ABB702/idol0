"""知识库仓储（app.db.kb_repo）集成测试：入库、重复 URL、回滚、删除、首次构建替换、概览统计。

**Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.6, 5.7, 5.8, 7.10, 12.10**
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import psycopg
import pytest

from app.content.chunk_types import ChildChunkPlan, ChunkPlan, ParentChunkPlan
from app.db.errors import DeleteError, DuplicateSourceUrl, IngestError
from app.db.kb_repo import (
    INITIAL_BATCH,
    NewDocument,
    delete_document,
    ingest_document,
    overview_stats,
    replace_initial_batch_document,
)
from tests.integration.db_support import rollback_scope


def _vec(i: int = 0) -> list[float]:
    v = [0.0] * 1024
    v[i % 1024] = 1.0
    return v


def _plan(n_parents: int = 2, n_children: int = 2, text: str = "使用 v-model 指令绑定 defineProps 数据") -> ChunkPlan:
    parents = []
    pos = 0
    for ps in range(1, n_parents + 1):
        children = []
        cpos = pos
        for cs in range(1, n_children + 1):
            content = f"{text} {ps}-{cs}"
            children.append(ChildChunkPlan(seq=cs, content=content, start=cpos, end=cpos + len(content)))
            cpos += len(content)
        pcontent = "".join(c.content for c in children)
        parents.append(ParentChunkPlan(seq=ps, content=pcontent, start=pos, end=cpos, children=tuple(children)))
        pos = cpos
    return ChunkPlan(parents=tuple(parents))


def _doc(url: str = "https://example.com/a", *, topic: str = "前端", site: str = "example.com",
         batch: str = INITIAL_BATCH, n_parents: int = 2, n_children: int = 2) -> NewDocument:
    plan = _plan(n_parents, n_children)
    return NewDocument(
        source_url=url,
        source_site=site,
        topic=topic,
        ingest_batch=batch,
        crawled_at=datetime(2025, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        content_hash="a" * 64,
        simhash=0x0123456789ABCDEF,
        markdown=plan.full_text(),
        plan=plan,
        embeddings=[_vec(i) for i in range(plan.child_count())],
    )


async def _counts(conn: psycopg.AsyncConnection) -> tuple[int, int, int, int, int]:
    cur = await conn.execute(
        "SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM parent_chunks),"
        " (SELECT count(*) FROM child_chunks), (SELECT n_docs FROM bm25_corpus_stats WHERE id = 1),"
        " (SELECT count(*) FROM bm25_term_stats)"
    )
    return tuple(await cur.fetchone())  # type: ignore[return-value]


async def test_ingest_writes_all_parts_and_bm25(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        before = await _counts(db_conn)
        result = await ingest_document(db_conn, _doc())
        assert (result.parent_count, result.child_count) == (2, 4)
        after = await _counts(db_conn)
        assert after[0] - before[0] == 1
        assert after[1] - before[1] == 2
        assert after[2] - before[2] == 4
        assert after[3] - before[3] == 4  # 触发器维护 n_docs（子块数）
        cur = await db_conn.execute(
            "SELECT bool_and(tsv @@ '''v-model'''::tsquery), bool_and(doc_len > 0),"
            " bool_and(embedding IS NOT NULL) FROM child_chunks WHERE document_id = %s",
            (result.document_id,),
        )
        assert await cur.fetchone() == (True, True, True)
        cur = await db_conn.execute("SELECT simhash::text FROM documents WHERE id = %s", (result.document_id,))
        assert (await cur.fetchone())[0] == format(0x0123456789ABCDEF, "064b")  # type: ignore[index]


async def test_duplicate_source_url_rejected_and_original_unchanged(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        await ingest_document(db_conn, _doc())
        before = await _counts(db_conn)
        with pytest.raises(DuplicateSourceUrl) as excinfo:
            await ingest_document(db_conn, _doc(n_parents=1))
        assert excinfo.value.source_url == "https://example.com/a"
        assert "https://example.com/a" in str(excinfo.value)
        assert await _counts(db_conn) == before


@pytest.mark.parametrize("kind", ["count_mismatch", "bad_dim", "bad_topic"])
async def test_failure_rolls_back_everything(db_conn: psycopg.AsyncConnection, kind: str) -> None:
    async with rollback_scope(db_conn):
        before = await _counts(db_conn)
        doc = _doc()
        if kind == "count_mismatch":
            doc = replace(doc, embeddings=doc.embeddings[:-1])
        elif kind == "bad_dim":
            # 最后一个子块向量维度错误：此前的 Document / Parent / Child 都已写入，必须全部回滚
            doc = replace(doc, embeddings=[*doc.embeddings[:-1], [0.1] * 10])
        else:
            doc = replace(doc, topic="不存在的主题")
        with pytest.raises(IngestError) as excinfo:
            await ingest_document(db_conn, doc)
        assert excinfo.value.source_url == doc.source_url
        assert excinfo.value.reason
        assert doc.source_url in str(excinfo.value)
        assert await _counts(db_conn) == before


async def test_delete_cascades_and_restores_bm25(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        before = await _counts(db_conn)
        result = await ingest_document(db_conn, _doc())
        assert await delete_document(db_conn, result.document_id) is True
        assert await _counts(db_conn) == before
        assert await delete_document(db_conn, result.document_id) is False


async def test_delete_failure_raises_and_keeps_state(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        result = await ingest_document(db_conn, _doc())
        before = await _counts(db_conn)
        # 临时触发器让级联删除 Child 时失败，模拟删除中途出错
        await db_conn.execute(
            "CREATE FUNCTION _fail_del() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN"
            " RAISE EXCEPTION 'boom'; END $$"
        )
        await db_conn.execute(
            "CREATE TRIGGER _fail_del_trg BEFORE DELETE ON parent_chunks FOR EACH ROW EXECUTE FUNCTION _fail_del()"
        )
        with pytest.raises(DeleteError):
            await delete_document(db_conn, result.document_id)
        await db_conn.execute("DROP TRIGGER _fail_del_trg ON parent_chunks")
        assert await _counts(db_conn) == before


async def test_replace_initial_batch_only_touches_initial_document(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        old = await ingest_document(db_conn, _doc("https://example.com/a", n_parents=1, n_children=1))
        daily = await ingest_document(db_conn, _doc("https://example.com/d", batch="2025-01-02"))
        base = await _counts(db_conn)

        new = await replace_initial_batch_document(db_conn, _doc("https://example.com/a", n_parents=2, n_children=3))
        assert new.replaced is True and new.document_id != old.document_id
        after = await _counts(db_conn)
        assert after[0] == base[0]  # 文档数不变
        assert after[2] == base[2] - 1 + 6
        cur = await db_conn.execute("SELECT count(*) FROM documents WHERE id = ANY(%s)", ([old.document_id, daily.document_id],))
        assert (await cur.fetchone())[0] == 1  # type: ignore[index]  旧文档已删，每日文档仍在

        # 同 URL 属于每日批次：不删除，拒绝写入，整体保持原状
        before = await _counts(db_conn)
        with pytest.raises(DuplicateSourceUrl):
            await replace_initial_batch_document(db_conn, _doc("https://example.com/d"))
        assert await _counts(db_conn) == before

        # 替换过程中写入失败：旧的首次构建文档必须保留
        before = await _counts(db_conn)
        bad = replace(_doc("https://example.com/a"), topic="不存在的主题")
        with pytest.raises(IngestError):
            await replace_initial_batch_document(db_conn, bad)
        assert await _counts(db_conn) == before


async def test_replace_without_existing_acts_as_ingest(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        result = await replace_initial_batch_document(db_conn, _doc("https://example.com/new"))
        assert result.replaced is False and result.child_count == 4


async def test_overview_stats_consistency(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        # 清空事务内可见数据，使“空库”断言成立（回滚后恢复）
        await db_conn.execute("DELETE FROM documents")
        empty = await overview_stats(db_conn)
        assert empty.total_documents == 0 and empty.total_child_chunks == 0
        assert empty.by_site == {} and all(s.documents == 0 and s.child_chunks == 0 for s in empty.by_topic.values())

        await ingest_document(db_conn, _doc("https://a.com/1", topic="ai", site="a.com", n_parents=1, n_children=1))
        await ingest_document(db_conn, _doc("https://a.com/2", topic="ai", site="a.com", n_parents=1, n_children=2))
        await ingest_document(db_conn, _doc("https://b.com/1", topic="前端", site="b.com", n_parents=2, n_children=2))
        stats = await overview_stats(db_conn)
        assert (stats.total_documents, stats.total_child_chunks) == (3, 7)
        assert (stats.by_topic["ai"].documents, stats.by_topic["ai"].child_chunks) == (2, 3)
        assert (stats.by_topic["前端"].documents, stats.by_topic["前端"].child_chunks) == (1, 4)
        assert stats.by_topic["java后端"].documents == 0
        assert stats.by_site == {"a.com": 2, "b.com": 1}
        assert sum(s.documents for s in stats.by_topic.values()) == sum(stats.by_site.values()) == 3
