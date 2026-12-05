"""属性 50：入库原子性与来源 URL 唯一（数据库属性）。

对任意 Parent / Child 结构、向量、元数据与任意注入的失败点（切分、向量生成、任一表写入）：

- 入库要么完整存在（Parent / Child / 向量数量与内容一致、BM25 统计量相应增加），
  要么库中不存在该文档的任何部分且 BM25 统计量不变；
- 再次写入相同来源 URL 一定失败，原文档及其全部 Chunk、BM25 统计量保持不变；
- 删除同样原子：成功后 Parent / Child / 向量全部消失且 BM25 统计量回到入库前；失败时删除前状态完整保留。

每个样例使用独立连接并在 SAVEPOINT 中工作，结束时无条件回滚，样例间互不可见。

**Validates: Requirements 5.4, 5.7, 5.8, 7.10**
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

import psycopg
import pytest
from hypothesis import given
from hypothesis import strategies as st

from app.content.chunk_types import ChildChunkPlan, ChunkPlan, ParentChunkPlan
from app.db.errors import DeleteError, DuplicateSourceUrl, IngestError
from app.db.kb_repo import (
    INITIAL_BATCH,
    NewDocument,
    delete_document,
    ingest_document,
)
from tests.integration.db_support import isolated_conn, rollback_scope, run_async

# DSN 含密码：通过模块级容器传递，避免作为 @given 测试参数出现在 hypothesis 的失败报告里
_DSN: list[str] = []


@pytest.fixture(autouse=True)
def _dsn_holder(db_dsn: str) -> None:
    _DSN[:] = [db_dsn]


DIM = 1024
TOPICS = ("ai", "音视频", "java后端", "前端")

# --------------------------------------------------------------------------- 生成策略

_WORDS = ["使用", "v-model", "defineProps", "Vue", "组件", "useState", "pgvector", "HNSW", "123", "知识库", "RAG"]
_free_text = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"), max_size=24
)
contents = st.one_of(
    st.lists(st.sampled_from(_WORDS), min_size=0, max_size=6).map(" ".join),
    _free_text,
    st.tuples(st.sampled_from(_WORDS), _free_text).map(" ".join),
)
# 文档结构：Parent 列表，每个 Parent 是 Child 内容列表（允许空 Parent / 空文档）
structures = st.lists(st.lists(contents, min_size=0, max_size=3), min_size=0, max_size=3)
url_ids = st.integers(min_value=0, max_value=10**9)


@dataclass(frozen=True)
class Spec:
    structure: list[list[str]]
    topic: str
    site: str
    batch: str
    url_id: int
    seed: int

    @property
    def url(self) -> str:
        return f"https://p50.example.com/doc/{self.url_id}"

    @property
    def n_children(self) -> int:
        return sum(len(p) for p in self.structure)


@st.composite
def specs(draw: st.DrawFn, url_id: int | None = None) -> Spec:
    return Spec(
        structure=draw(structures),
        topic=draw(st.sampled_from(TOPICS)),
        site=draw(st.sampled_from(["a.example.com", "b.example.com", "c.example.org"])),
        batch=draw(st.sampled_from([INITIAL_BATCH, "2025-01-02", "2025-12-31"])),
        url_id=draw(url_ids) if url_id is None else url_id,
        seed=draw(st.integers(min_value=0, max_value=DIM - 1)),
    )


def _vec(i: int) -> list[float]:
    v = [0.0] * DIM
    v[i % DIM] = 1.0
    return v


def _plan(structure: list[list[str]]) -> ChunkPlan:
    parents: list[ParentChunkPlan] = []
    pos = 0
    for ps, child_texts in enumerate(structure, start=1):
        children: list[ChildChunkPlan] = []
        cpos = pos
        for cs, text in enumerate(child_texts, start=1):
            children.append(ChildChunkPlan(seq=cs, content=text, start=cpos, end=cpos + len(text)))
            cpos += len(text)
        pcontent = "".join(c.content for c in children)
        parents.append(ParentChunkPlan(seq=ps, content=pcontent, start=pos, end=cpos, children=tuple(children)))
        pos = cpos
    return ChunkPlan(parents=tuple(parents))


def make_doc(spec: Spec, *, plan: ChunkPlan | None = None, embeddings: list[list[float]] | None = None) -> NewDocument:
    plan = plan if plan is not None else _plan(spec.structure)
    if embeddings is None:
        embeddings = [_vec(spec.seed + i) for i in range(plan.child_count())]
    return NewDocument(
        source_url=spec.url,
        source_site=spec.site,
        topic=spec.topic,
        ingest_batch=spec.batch,
        crawled_at=datetime(2025, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        content_hash="a" * 64,
        simhash=0x0123456789ABCDEF,
        markdown=plan.full_text(),
        plan=plan,
        embeddings=embeddings,
        title="标题",
    )


# --------------------------------------------------------------------------- 失败注入

_INJECT_INSERT_TRIGGER = """
CREATE FUNCTION _p50_fail_ins() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
  IF (SELECT count(*) FROM {table} WHERE document_id = NEW.document_id) = {nth} THEN
    RAISE EXCEPTION 'p50 injected failure';
  END IF;
  RETURN NEW;
END $$
"""
_INJECT_DELETE_TRIGGER = """
CREATE FUNCTION _p50_fail_del() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
  RAISE EXCEPTION 'p50 injected failure';
END $$
"""


@dataclass(frozen=True)
class Fault:
    kind: str
    index: int = 0  # 向量下标 / 第几行之后失败（0 起）


def applicable_faults(spec: Spec) -> list[str]:
    kinds = ["topic", "batch", "hash", "count_extra"]
    if spec.n_children >= 1:
        kinds += ["count_short", "bad_dim", "nan_vector", "dup_child_seq", "trigger_child"]
    if spec.structure:
        kinds += ["trigger_parent", "dup_parent_seq"]
    return kinds


@st.composite
def faulty_specs(draw: st.DrawFn) -> tuple[Spec, Fault]:
    spec = draw(specs())
    kind = draw(st.sampled_from(applicable_faults(spec)))
    if kind in ("bad_dim", "nan_vector", "trigger_child"):
        index = draw(st.integers(min_value=0, max_value=spec.n_children - 1))
    elif kind == "trigger_parent":
        index = draw(st.integers(min_value=0, max_value=len(spec.structure) - 1))
    else:
        index = 0
    return spec, Fault(kind, index)


async def apply_fault(conn: psycopg.AsyncConnection, spec: Spec, fault: Fault) -> NewDocument:
    """按失败点构造必然失败的待入库文档；需要触发器的失败点在连接上先安装触发器。"""
    doc = make_doc(spec)
    kind = fault.kind
    if kind == "topic":
        return replace(doc, topic="不存在的主题")  # documents 写入失败
    if kind == "batch":
        return replace(doc, ingest_batch="not-a-date")  # documents 写入失败
    if kind == "hash":
        return replace(doc, content_hash="b" * 65)  # documents 写入失败
    if kind == "count_short":
        return replace(doc, embeddings=list(doc.embeddings[:-1]))  # 向量生成：数量不足
    if kind == "count_extra":
        return replace(doc, embeddings=[*doc.embeddings, _vec(0)])  # 向量生成：数量过多
    if kind == "bad_dim":
        embs = [list(v) for v in doc.embeddings]
        embs[fault.index] = [0.5] * 10
        return replace(doc, embeddings=embs)
    if kind == "nan_vector":
        embs = [list(v) for v in doc.embeddings]
        embs[fault.index][3] = math.nan
        return replace(doc, embeddings=embs)
    if kind == "dup_child_seq":  # 切分：同一 Parent 内 Child 顺序号重复
        parents = list(doc.plan.parents)
        i = next(i for i, p in enumerate(parents) if p.children)
        p = parents[i]
        parents[i] = replace(p, children=(*p.children, p.children[0]))
        plan = ChunkPlan(parents=tuple(parents))
        return make_doc(spec, plan=plan)
    if kind == "dup_parent_seq":  # 切分：Parent 顺序号重复
        plan = ChunkPlan(parents=(*doc.plan.parents, doc.plan.parents[0]))
        return make_doc(spec, plan=plan)
    if kind in ("trigger_parent", "trigger_child"):
        table = "parent_chunks" if kind == "trigger_parent" else "child_chunks"
        await conn.execute(
            _INJECT_INSERT_TRIGGER.format(table=table, nth=int(fault.index))  # type: ignore[arg-type]
        )
        await conn.execute(
            f"CREATE TRIGGER _p50_fail_trg BEFORE INSERT ON {table} FOR EACH ROW EXECUTE FUNCTION _p50_fail_ins()"  # type: ignore[arg-type]
        )
        return doc
    raise AssertionError(f"未知失败点: {kind}")


# --------------------------------------------------------------------------- 状态快照

BM25State = tuple[tuple[int, int], dict[str, int]]


async def bm25_state(conn: psycopg.AsyncConnection) -> BM25State:
    cur = await conn.execute("SELECT n_docs, total_len FROM bm25_corpus_stats WHERE id = 1")
    n_docs, total_len = await cur.fetchone()  # type: ignore[misc]
    cur = await conn.execute("SELECT term, df FROM bm25_term_stats")
    return (int(n_docs), int(total_len)), {t: int(d) for t, d in await cur.fetchall()}


async def full_state(conn: psycopg.AsyncConnection) -> dict[str, Any]:
    """库中与知识库相关的全部可观察状态：三张表的全量行 + BM25 统计量。"""
    state: dict[str, Any] = {}
    cur = await conn.execute(
        "SELECT id, source_url, source_site, topic, ingest_batch, content_hash, simhash::text, markdown"
        " FROM documents ORDER BY id"
    )
    state["documents"] = await cur.fetchall()
    cur = await conn.execute("SELECT id, document_id, seq, content FROM parent_chunks ORDER BY id")
    state["parents"] = await cur.fetchall()
    cur = await conn.execute(
        "SELECT id, parent_id, document_id, seq, content, overlap_len, code_langs, embedding::text,"
        " tsv::text, doc_len FROM child_chunks ORDER BY id"
    )
    state["children"] = await cur.fetchall()
    state["bm25"] = await bm25_state(conn)
    return state


async def document_parts(conn: psycopg.AsyncConnection, url: str) -> tuple[int, int, int]:
    """某来源 URL 对应的 (Document 行数, Parent 行数, Child 行数)。"""
    cur = await conn.execute(
        "SELECT (SELECT count(*) FROM documents WHERE source_url = %s),"
        " (SELECT count(*) FROM parent_chunks p JOIN documents d ON d.id = p.document_id WHERE d.source_url = %s),"
        " (SELECT count(*) FROM child_chunks c JOIN documents d ON d.id = c.document_id WHERE d.source_url = %s)",
        (url, url, url),
    )
    return tuple(int(x) for x in await cur.fetchone())  # type: ignore[return-value,misc]


async def seed_existing(conn: psycopg.AsyncConnection, existing: list[Spec]) -> None:
    """先成功入库若干文档，使 BM25 统计量非平凡；URL 去重避免预置文档自身冲突。"""
    seen: set[str] = set()
    for i, s in enumerate(existing):
        s = replace(s, url_id=10**9 + 1 + i)  # 与被测文档的 URL 区间错开
        if s.url in seen:
            continue
        seen.add(s.url)
        await ingest_document(conn, make_doc(s))


# --------------------------------------------------------------------------- 属性检查


async def check_success_is_complete(conn: psycopg.AsyncConnection, spec: Spec) -> None:
    before = await bm25_state(conn)
    doc = make_doc(spec)
    result = await ingest_document(conn, doc)

    n_parents = len(spec.structure)
    assert (result.parent_count, result.child_count) == (n_parents, spec.n_children)

    cur = await conn.execute("SELECT count(*) FROM documents WHERE id = %s", (result.document_id,))
    assert (await cur.fetchone())[0] == 1  # type: ignore[index]

    cur = await conn.execute("SELECT seq, content FROM parent_chunks WHERE document_id = %s ORDER BY seq", (result.document_id,))
    assert await cur.fetchall() == [(p.seq, p.content) for p in doc.plan.parents]

    cur = await conn.execute(
        "SELECT p.seq, c.seq, c.content, c.embedding FROM child_chunks c"
        " JOIN parent_chunks p ON p.id = c.parent_id WHERE c.document_id = %s ORDER BY p.seq, c.seq",
        (result.document_id,),
    )
    rows = await cur.fetchall()
    expected = [(p.seq, c.seq, c.content) for p in doc.plan.parents for c in p.children]
    assert [(r[0], r[1], r[2]) for r in rows] == expected
    # Child 数 == 向量数，且每个 Child 恰好存放自己的向量
    assert len(rows) == len(doc.embeddings) == spec.n_children
    for row, vec in zip(rows, doc.embeddings):
        assert [float(x) for x in row[3].to_list()] == list(vec)

    # BM25 统计量相应增加：n_docs += 子块数，total_len += 新子块 doc_len 之和，df 按词项逐一增加
    cur = await conn.execute("SELECT COALESCE(sum(doc_len), 0) FROM child_chunks WHERE document_id = %s", (result.document_id,))
    added_len = int((await cur.fetchone())[0])  # type: ignore[index]
    cur = await conn.execute(
        "SELECT u.lexeme, count(*) FROM child_chunks c, unnest(c.tsv) AS u WHERE c.document_id = %s GROUP BY u.lexeme",
        (result.document_id,),
    )
    added_terms = {t: int(n) for t, n in await cur.fetchall()}
    (n0, l0), terms0 = before
    after = await bm25_state(conn)
    assert after[0] == (n0 + spec.n_children, l0 + added_len)
    expected_terms = dict(terms0)
    for term, n in added_terms.items():
        expected_terms[term] = expected_terms.get(term, 0) + n
    assert after[1] == expected_terms


async def check_failure_leaves_nothing(conn: psycopg.AsyncConnection, spec: Spec, fault: Fault) -> None:
    doc = await apply_fault(conn, spec, fault)
    before = await full_state(conn)
    try:
        await ingest_document(conn, doc)
    except IngestError as exc:
        assert exc.source_url == spec.url
        assert exc.reason
        assert spec.url in str(exc)
    else:
        raise AssertionError(f"失败点 {fault} 应使入库失败")
    # 库中不存在该文档的任何部分，BM25 统计量不变，其它文档不受影响
    assert await document_parts(conn, spec.url) == (0, 0, 0)
    assert await full_state(conn) == before


async def check_duplicate_url_rejected(conn: psycopg.AsyncConnection, first: Spec, second: Spec) -> None:
    second = replace(second, url_id=first.url_id)
    await ingest_document(conn, make_doc(first))
    before = await full_state(conn)
    try:
        await ingest_document(conn, make_doc(second))
    except DuplicateSourceUrl as exc:
        assert exc.source_url == first.url
        assert first.url in str(exc)
    else:
        raise AssertionError("相同来源 URL 的再次写入应失败")
    assert await full_state(conn) == before  # 原文档及其全部 Chunk、BM25 统计量不变


async def check_delete_atomic(conn: psycopg.AsyncConnection, spec: Spec, fail_table: str) -> None:
    before_ingest = await full_state(conn)
    result = await ingest_document(conn, make_doc(spec))
    after_ingest = await full_state(conn)

    # 失败的删除：整体回滚，删除前的状态完整保留
    await conn.execute(_INJECT_DELETE_TRIGGER)  # type: ignore[arg-type]
    await conn.execute(
        f"CREATE TRIGGER _p50_fail_trg BEFORE DELETE ON {fail_table} FOR EACH ROW EXECUTE FUNCTION _p50_fail_del()"  # type: ignore[arg-type]
    )
    try:
        await delete_document(conn, result.document_id)
    except DeleteError:
        pass
    else:
        raise AssertionError("注入失败后删除应失败")
    assert await full_state(conn) == after_ingest

    # 成功的删除：Parent / Child / 向量全部消失，BM25 统计量回到入库前
    await conn.execute(f"DROP TRIGGER _p50_fail_trg ON {fail_table}")  # type: ignore[arg-type]
    assert await delete_document(conn, result.document_id) is True
    assert await document_parts(conn, spec.url) == (0, 0, 0)
    assert await full_state(conn) == before_ingest


# --------------------------------------------------------------------------- 属性测试


@given(spec=specs(), existing=st.lists(specs(), max_size=2))
def test_p50_successful_ingest_is_complete(spec: Spec, existing: list[Spec]) -> None:
    """成功入库：Document、全部 Parent、Child 与向量完整存在，Child 数与向量数一致，BM25 统计量相应增加。

    **Validates: Requirements 5.7**
    """

    async def body() -> None:
        async with isolated_conn(_DSN[0]) as conn, rollback_scope(conn):
            await seed_existing(conn, existing)
            await check_success_is_complete(conn, spec)

    run_async(body())


@given(case=faulty_specs(), existing=st.lists(specs(), max_size=2))
def test_p50_failed_ingest_leaves_no_trace(case: tuple[Spec, Fault], existing: list[Spec]) -> None:
    """任意失败点：整体回滚，库中无该文档的任何部分，BM25 统计量与其它数据全部不变。

    **Validates: Requirements 5.7, 7.10**
    """
    spec, fault = case

    async def body() -> None:
        async with isolated_conn(_DSN[0]) as conn, rollback_scope(conn):
            await seed_existing(conn, existing)
            await check_failure_leaves_nothing(conn, spec, fault)

    run_async(body())


@given(first=specs(), second=specs(), existing=st.lists(specs(), max_size=2))
def test_p50_duplicate_source_url_rejected(first: Spec, second: Spec, existing: list[Spec]) -> None:
    """再次写入相同来源 URL 一定失败，原文档及其全部 Chunk 与 BM25 统计量保持不变。

    **Validates: Requirements 5.8**
    """

    async def body() -> None:
        async with isolated_conn(_DSN[0]) as conn, rollback_scope(conn):
            await seed_existing(conn, existing)
            await check_duplicate_url_rejected(conn, first, second)

    run_async(body())


@st.composite
def delete_cases(draw: st.DrawFn) -> tuple[Spec, str]:
    spec = draw(specs())
    tables = ["documents"]
    if spec.structure:
        tables.append("parent_chunks")
    if spec.n_children:
        tables.append("child_chunks")
    return spec, draw(st.sampled_from(tables))


@given(case=delete_cases(), existing=st.lists(specs(), max_size=2))
def test_p50_delete_is_atomic(case: tuple[Spec, str], existing: list[Spec]) -> None:
    """删除原子：失败时删除前状态完整保留；成功后 Parent / Child / 向量全部消失且 BM25 统计量回到入库前。

    **Validates: Requirements 5.4**
    """
    spec, fail_table = case

    async def body() -> None:
        async with isolated_conn(_DSN[0]) as conn, rollback_scope(conn):
            await seed_existing(conn, existing)
            await check_delete_atomic(conn, spec, fail_table)

    run_async(body())
