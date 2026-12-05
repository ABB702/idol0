"""属性 17：BM25 排序与参考实现一致（数据库属性）。

对任意小规模随机语料与查询，``bm25_search`` 返回的结果与同公式（Lucene 风格 IDF、``k1``、``b``）
的纯 Python 参考实现在浮点容差内一致：

- 返回条数 == min(N, 匹配数)，且不超过 N；
- 结果按 ``(-score, id)`` 排序（分数降序、同分按标识升序），且每条分数与参考分数一致；
- 第 i 名的分数与参考排序第 i 名的分数一致；参考分数在容差内并列的“簇”内，只要求命中集合一致
  （簇被 N 截断时要求是该簇的子集），簇之间的先后顺序必须与参考一致。

参考实现只依赖 ``child_chunks`` 中已存储的 tsvector（词项与位置数）与 ``doc_len``，
N、df、avgdl 全部由 Python 从这些数据重新统计，不读取 SQL 打分使用的 ``bm25_*_stats`` 表，
因此同时校验了统计量触发器与打分 SQL 的一致性。

每个样例使用独立连接并在 SAVEPOINT 中工作，结束时无条件回滚，样例间互不可见。

**Validates: Requirements 9.1, 9.2**
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

import psycopg
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.content.chunk_types import ChildChunkPlan, ChunkPlan, ParentChunkPlan
from app.db.kb_repo import INITIAL_BATCH, NewDocument, ingest_document
from app.retrieval.bm25 import DEFAULT_B, DEFAULT_K1, bm25_search, query_terms
from tests.integration.db_support import isolated_conn, rollback_scope, run_async

# DSN 含密码：通过模块级容器传递，避免作为 @given 测试参数出现在 hypothesis 的失败报告里
_DSN: list[str] = []


@pytest.fixture(autouse=True)
def _dsn_holder(db_dsn: str) -> None:
    _DSN[:] = [db_dsn]


DIM = 1024
REL_TOL = 1e-9
ABS_TOL = 1e-12

# --------------------------------------------------------------------------- 生成策略

# 中文词、带 - . _ 的标识符、驼峰与普通英文词；少量词项使词频、df 与文档长度分布有足够变化
_CJK = ["数据库", "连接池", "缓存", "策略", "组件", "配置", "知识库", "检索"]
_IDENTS = ["v-model", "use_state", "vue.config.js", "ref-sync"]
_OTHERS = ["defineProps", "ipcRenderer", "vue", "react", "hook"]
VOCAB = _CJK + _IDENTS + _OTHERS

_chunk_text = st.lists(st.sampled_from(VOCAB), min_size=1, max_size=14).map(" ".join)
corpora = st.lists(_chunk_text, min_size=1, max_size=12)


@st.composite
def queries(draw: st.DrawFn) -> str:
    words = draw(st.lists(st.sampled_from([*VOCAB, "完全不存在的词"]), min_size=1, max_size=4))
    # 标识符 / 驼峰大小写不敏感：随机把部分词转大写，参考实现使用库实际解析出的词项
    words = [w.upper() if draw(st.booleans()) and w.isascii() else w for w in words]
    return " ".join(words)


# None 表示使用默认参数；其余为显式 (k1, b)，覆盖 k1 = 0、b 取 0 / 1 的边界
params = st.one_of(
    st.none(),
    st.tuples(
        st.one_of(st.sampled_from([0.0, DEFAULT_K1, 2.0]), st.floats(min_value=0.0, max_value=5.0)),
        st.one_of(st.sampled_from([0.0, DEFAULT_B, 1.0]), st.floats(min_value=0.0, max_value=1.0)),
    ),
)
limits = st.integers(min_value=0, max_value=15)


# --------------------------------------------------------------------------- 参考实现


@dataclass(frozen=True)
class Chunk:
    id: int
    doc_len: int
    tf: dict[str, int]  # 词项 -> 词频（tsvector 中的位置数）


def reference_scores(chunks: list[Chunk], terms: list[str], k1: float, b: float) -> dict[int, float]:
    """纯 Python 参考实现：返回所有至少含一个查询词项的 Chunk 的 BM25 分数。"""
    n_docs = len(chunks)
    avgdl = sum(c.doc_len for c in chunks) / n_docs
    df = {t: sum(1 for c in chunks if t in c.tf) for t in terms}
    scores: dict[int, float] = {}
    for c in chunks:
        total = 0.0
        matched = False
        for t in terms:
            tf = c.tf.get(t)
            if tf is None:
                continue
            matched = True
            idf = math.log(1 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
            total += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * c.doc_len / avgdl))
        if matched:
            scores[c.id] = total
    return scores


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def tie_clusters(ranked: list[tuple[int, float]]) -> list[list[int]]:
    """把参考排序（已按 (-score, id) 排好）切成相邻分数在容差内的簇。"""
    clusters: list[list[int]] = []
    prev: float | None = None
    for cid, score in ranked:
        if prev is not None and close(prev, score):
            clusters[-1].append(cid)
        else:
            clusters.append([cid])
        prev = score
    return clusters


# --------------------------------------------------------------------------- 入库与读取


def _vec(i: int) -> list[float]:
    v = [0.0] * DIM
    v[i % DIM] = 1.0
    return v


async def ingest_corpus(conn: psycopg.AsyncConnection, contents: list[str]) -> None:
    """每个 content 作为一个 Child_Chunk 写入同一 Parent。"""
    children: list[ChildChunkPlan] = []
    pos = 0
    for seq, content in enumerate(contents, start=1):
        children.append(ChildChunkPlan(seq=seq, content=content, start=pos, end=pos + len(content)))
        pos += len(content)
    parent = ParentChunkPlan(seq=1, content="".join(contents), start=0, end=pos, children=tuple(children))
    plan = ChunkPlan(parents=(parent,))
    await ingest_document(
        conn,
        NewDocument(
            source_url="https://p17.example.com/doc",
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


async def load_chunks(conn: psycopg.AsyncConnection) -> list[Chunk]:
    """读取库中全部 Child_Chunk 的 doc_len 与 tsvector 词频（参考实现的唯一输入）。"""
    cur = await conn.execute("SELECT id, doc_len FROM child_chunks")
    doc_len = {int(r[0]): int(r[1]) for r in await cur.fetchall()}
    cur = await conn.execute(
        "SELECT c.id, u.lexeme, COALESCE(cardinality(u.positions), 1)"
        " FROM child_chunks c CROSS JOIN LATERAL unnest(c.tsv) AS u(lexeme, positions, weights)"
    )
    tfs: dict[int, dict[str, int]] = defaultdict(dict)
    for cid, lexeme, tf in await cur.fetchall():
        tfs[int(cid)][lexeme] = int(tf)
    return [Chunk(cid, dl, tfs.get(cid, {})) for cid, dl in doc_len.items()]


# --------------------------------------------------------------------------- 属性检查


async def check_matches_reference(
    conn: psycopg.AsyncConnection, contents: list[str], query: str, prm: tuple[float, float] | None, limit: int
) -> None:
    await ingest_corpus(conn, contents)
    chunks = await load_chunks(conn)
    assert len(chunks) == len(contents)

    k1, b = prm if prm is not None else (DEFAULT_K1, DEFAULT_B)
    terms = await query_terms(conn, query)
    ref = reference_scores(chunks, terms, k1, b) if terms else {}
    ranked = sorted(ref.items(), key=lambda kv: (-kv[1], kv[0]))

    if prm is None:
        hits = await bm25_search(conn, query, limit)
    else:
        hits = await bm25_search(conn, query, limit, k1=prm[0], b=prm[1])

    # 条数：min(N, 匹配数)，且不超过 N
    assert len(hits) <= limit
    assert len(hits) == min(limit, len(ranked))
    assert len({h.id for h in hits}) == len(hits)

    # 排序：分数降序、同分按标识升序（库内分数自身满足全序）
    keys = [(-h.score, h.id) for h in hits]
    assert keys == sorted(keys)

    # 每条分数与参考一致且非负
    for h in hits:
        assert h.id in ref, f"命中了参考实现认为不匹配的 Chunk {h.id}"
        assert h.score >= 0
        assert close(h.score, ref[h.id]), (h.id, h.score, ref[h.id])

    # 第 i 名分数与参考排序第 i 名分数一致
    for h, (_, ref_score) in zip(hits, ranked):
        assert close(h.score, ref_score)

    # 簇间顺序与参考一致；完整落入前 N 的簇命中集合相等，被截断的簇是子集
    pos = 0
    for cluster in tie_clusters(ranked):
        if pos >= len(hits):
            break
        taken = [h.id for h in hits[pos : pos + len(cluster)]]
        pos += len(taken)
        if len(taken) == len(cluster):
            assert set(taken) == set(cluster)
        else:
            assert set(taken) <= set(cluster)


@settings(deadline=None, max_examples=60, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(contents=corpora, query=queries(), prm=params, limit=limits)
def test_p17_bm25_matches_python_reference(
    contents: list[str], query: str, prm: tuple[float, float] | None, limit: int
) -> None:
    """排序、分数与条数与同公式 Python 参考实现在浮点容差内一致，且返回条数不超过 N。

    **Validates: Requirements 9.1, 9.2**
    """

    async def body() -> None:
        async with isolated_conn(_DSN[0]) as conn, rollback_scope(conn):
            await check_matches_reference(conn, contents, query, prm, limit)

    run_async(body())
