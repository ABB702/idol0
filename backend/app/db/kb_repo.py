"""知识库仓储：Document / Parent_Chunk / Child_Chunk / 向量的原子入库、删除与概览统计。

约定：

- 所有函数接收一条 ``psycopg.AsyncConnection``（来自连接池，或测试里的 ``db_conn``），自行用
  ``conn.transaction()`` 包裹写入：连接上没有事务时是独立事务，已在事务内时退化为 SAVEPOINT，
  因此失败只回滚本次操作。
- 向量由调用方先在事务外算好（``embeddings``），仓储不调用 Embedding_Client。
- ``tsv`` = ``to_tsvector('jiebacfg', 剔除标识符后的文本) || '标识符词项'::tsvector``，
  标识符提取与查询侧共用 ``app.retrieval.tokens``；``doc_len`` 与 BM25 统计量由触发器维护。
- 来源 URL 重复通过 ``INSERT ... ON CONFLICT (source_url) DO NOTHING`` 检测，不会让事务进入中止状态。
- 异常消息不含 DSN / 密码。
"""
from __future__ import annotations

import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import psycopg

from app.content.chunk_types import ChunkPlan
from app.content.simhash import to_bit_string
from app.db.errors import DeleteError, DuplicateSourceUrl, IngestError
from app.retrieval.tokens import build_doc_tsv_parts

__all__ = [
    "INITIAL_BATCH",
    "TOPICS",
    "NewDocument",
    "IngestResult",
    "TopicStats",
    "OverviewStats",
    "ingest_document",
    "replace_initial_batch_document",
    "delete_document",
    "overview_stats",
]

INITIAL_BATCH = "首次构建"
TOPICS: tuple[str, ...] = ("ai", "音视频", "java后端", "前端")
EMBEDDING_DIM = 1024


@dataclass(frozen=True)
class NewDocument:
    """待入库的 Document：元数据 + 切分结果 + 向量。

    ``embeddings`` 按 Parent 顺序号、再按 Child 顺序号展平，数量必须等于 Child 总数。
    ``simhash`` 为无符号 64 位整数。
    """

    source_url: str
    source_site: str
    topic: str
    ingest_batch: str
    crawled_at: datetime
    content_hash: str
    simhash: int
    markdown: str
    plan: ChunkPlan
    embeddings: Sequence[Sequence[float]]
    title: str | None = None
    author: str | None = None
    published_at: datetime | None = None
    build_site: str | None = None
    run_id: uuid.UUID | None = None


@dataclass(frozen=True)
class IngestResult:
    document_id: uuid.UUID
    parent_count: int
    child_count: int
    replaced: bool = False  # replace_initial_batch_document 是否删除了旧的首次构建文档


@dataclass(frozen=True)
class TopicStats:
    documents: int = 0
    child_chunks: int = 0


@dataclass(frozen=True)
class OverviewStats:
    total_documents: int = 0
    total_child_chunks: int = 0
    by_topic: dict[str, TopicStats] = field(default_factory=dict)
    by_site: dict[str, int] = field(default_factory=dict)


# --------------------------------------------------------------------------- 入库


async def ingest_document(conn: psycopg.AsyncConnection, doc: NewDocument) -> IngestResult:
    """单事务写入 Document、全部 Parent、Child 与向量。

    :raises DuplicateSourceUrl: 来源 URL 已存在（已有文档保持不变）。
    :raises IngestError: 其他任一步骤失败；整体回滚，库里不存在该文档的任何部分。
    """
    try:
        async with conn.transaction():
            return await _insert_document(conn, doc, replaced=False)
    except DuplicateSourceUrl:
        raise
    except Exception as exc:  # noqa: BLE001 - 任一步骤失败统一包装，事务已回滚
        raise IngestError(doc.source_url, _describe(exc)) from exc


async def replace_initial_batch_document(conn: psycopg.AsyncConnection, doc: NewDocument) -> IngestResult:
    """同一事务内删除同 URL 的"首次构建"批次文档，再写入新文档；每日批次的文档不受影响。

    若同 URL 的文档属于每日批次，不删除，写入因 URL 重复而抛出 :class:`DuplicateSourceUrl`。
    任何失败都会回滚整个事务，旧文档保持原状。
    """
    try:
        async with conn.transaction():
            cur = await conn.execute(
                "DELETE FROM documents WHERE source_url = %s AND ingest_batch = %s RETURNING id",
                (doc.source_url, INITIAL_BATCH),
            )
            replaced = await cur.fetchone() is not None
            return await _insert_document(conn, doc, replaced=replaced)
    except DuplicateSourceUrl:
        raise
    except Exception as exc:  # noqa: BLE001
        raise IngestError(doc.source_url, _describe(exc)) from exc


async def _insert_document(conn: psycopg.AsyncConnection, doc: NewDocument, *, replaced: bool) -> IngestResult:
    parents = sorted(doc.plan.parents, key=lambda p: p.seq)
    children_total = sum(len(p.children) for p in parents)
    if len(doc.embeddings) != children_total:
        raise ValueError(f"向量数量 {len(doc.embeddings)} 与 Child_Chunk 数量 {children_total} 不一致")
    vectors = [_vector_literal(v) for v in doc.embeddings]

    cur = await conn.execute(
        "INSERT INTO documents (source_url, source_site, title, author, published_at, crawled_at, topic,"
        " ingest_batch, build_site, run_id, content_hash, simhash, markdown)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::bit(64), %s)"
        " ON CONFLICT (source_url) DO NOTHING RETURNING id",
        (
            doc.source_url,
            doc.source_site,
            doc.title,
            doc.author,
            doc.published_at,
            doc.crawled_at,
            doc.topic,
            doc.ingest_batch,
            doc.build_site,
            doc.run_id,
            doc.content_hash,
            to_bit_string(doc.simhash),
            doc.markdown,
        ),
    )
    row = await cur.fetchone()
    if row is None:
        raise DuplicateSourceUrl(doc.source_url)
    document_id: uuid.UUID = row[0]

    parent_ids = {p.seq: uuid.uuid4() for p in parents}
    async with conn.cursor() as cur2:
        if parents:
            await cur2.executemany(
                "INSERT INTO parent_chunks (id, document_id, seq, content) VALUES (%s, %s, %s, %s)",
                [(parent_ids[p.seq], document_id, p.seq, p.content) for p in parents],
            )
        child_rows: list[tuple[Any, ...]] = []
        vector_iter = iter(vectors)
        for p in parents:
            for c in sorted(p.children, key=lambda c: c.seq):
                residual, ident_tsv = build_doc_tsv_parts(c.content)
                child_rows.append(
                    (
                        parent_ids[p.seq],
                        document_id,
                        c.seq,
                        c.content,
                        c.overlap_len,
                        list(c.code_langs),
                        next(vector_iter),
                        residual,
                        ident_tsv,
                    )
                )
        if child_rows:
            await cur2.executemany(
                "INSERT INTO child_chunks (parent_id, document_id, seq, content, overlap_len, code_langs,"
                " embedding, tsv)"
                " VALUES (%s, %s, %s, %s, %s, %s::text[], %s::vector,"
                " to_tsvector('jiebacfg', %s) || %s::tsvector)",
                child_rows,
            )
    return IngestResult(document_id, len(parents), children_total, replaced)


# --------------------------------------------------------------------------- 删除


async def delete_document(conn: psycopg.AsyncConnection, document_id: uuid.UUID) -> bool:
    """删除 Document，经 ``ON DELETE CASCADE`` 在同一事务里删除全部 Parent、Child 与向量，
    触发器同步递减 BM25 统计量。返回是否确实删除了一行。

    :raises DeleteError: 删除失败；事务已回滚，Document 及其全部 Chunk 保持删除前的状态。
    """
    try:
        async with conn.transaction():
            cur = await conn.execute("DELETE FROM documents WHERE id = %s RETURNING id", (document_id,))
            return await cur.fetchone() is not None
    except Exception as exc:  # noqa: BLE001
        raise DeleteError(document_id, _describe(exc)) from exc


# --------------------------------------------------------------------------- 概览统计


_OVERVIEW_SQL = """
WITH per_doc AS (
  SELECT d.topic, d.source_site, count(c.id) AS n_child
    FROM documents d
    LEFT JOIN child_chunks c ON c.document_id = d.id
   GROUP BY d.id
)
SELECT 'topic', topic, count(*), COALESCE(sum(n_child), 0)::bigint FROM per_doc GROUP BY topic
UNION ALL
SELECT 'site', source_site, count(*), COALESCE(sum(n_child), 0)::bigint FROM per_doc GROUP BY source_site
"""


async def overview_stats(conn: psycopg.AsyncConnection) -> OverviewStats:
    """知识库概览：Document / Child_Chunk 总数、按主题的两类计数、按来源站点的 Document 数。

    单条语句取自同一快照，总数由按主题的计数求和得出，因此各主题之和、各站点之和恒等于总数；
    四个主题始终都有条目（无数据为 0）；知识库为空时全部为 0。读取失败时异常原样抛出，由调用方处理。
    """
    cur = await conn.execute(_OVERVIEW_SQL)  # type: ignore[arg-type]
    by_topic: dict[str, TopicStats] = {t: TopicStats() for t in TOPICS}
    by_site: dict[str, int] = {}
    for kind, key, n_docs, n_child in await cur.fetchall():
        if kind == "topic":
            by_topic[key] = TopicStats(int(n_docs), int(n_child))
        else:
            by_site[key] = int(n_docs)
    return OverviewStats(
        total_documents=sum(s.documents for s in by_topic.values()),
        total_child_chunks=sum(s.child_chunks for s in by_topic.values()),
        by_topic=by_topic,
        by_site=by_site,
    )


# --------------------------------------------------------------------------- 内部工具


def _vector_literal(vector: Sequence[float]) -> str:
    """向量转 pgvector 文本字面量（``%s::vector``），不依赖连接上是否注册了 pgvector 类型。"""
    if len(vector) != EMBEDDING_DIM:
        raise ValueError(f"向量维度 {len(vector)} 不等于 {EMBEDDING_DIM}")
    values = [float(x) for x in vector]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("向量包含非有限数值")
    return "[" + ",".join(repr(x) for x in values) + "]"


def _describe(exc: BaseException) -> str:
    text = str(exc).strip()
    first = text.splitlines()[0] if text else ""
    return f"{type(exc).__name__}: {first}" if first else type(exc).__name__
