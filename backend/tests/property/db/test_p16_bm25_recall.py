"""属性 16：BM25 召回（数据库属性）。

对任意小规模随机语料（含中文词语与带连字符 / 点号 / 下划线 / 驼峰的英文技术标识符）以及语料中出现的任一词项：

- 包含该词项的 Child_Chunk 数量不超过 N 时，以该词项为查询的 BM25 结果恰好是全部这些 Child_Chunk；
- 匹配数超过 N 时，结果恰含 N 条，且每条都包含该词项；
- 标识符的大小写不同的查询得到相同结果（命中集合与分数都相同）。

期望集合由 Python 侧按语料原文（空白切分、小写比较）独立计算，不依赖被测 SQL。
每个样例使用独立连接并在 SAVEPOINT 中工作，结束时无条件回滚。

**Validates: Requirements 9.2**
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import psycopg
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.content.chunk_types import ChildChunkPlan, ChunkPlan, ParentChunkPlan
from app.db.kb_repo import INITIAL_BATCH, NewDocument, ingest_document
from app.retrieval.bm25 import Bm25Hit, bm25_search
from tests.integration.db_support import isolated_conn, rollback_scope, run_async

# DSN 含密码：通过模块级容器传递，避免作为 @given 测试参数出现在 hypothesis 的失败报告里
_DSN: list[str] = []


@pytest.fixture(autouse=True)
def _dsn_holder(db_dsn: str) -> None:
    _DSN[:] = [db_dsn]


DIM = 1024

# 词表：jieba 下稳定为单一词项的中文词、驼峰标识符（jieba 的 eng 词元，转小写）、
# 带 '-' / '.' / '_' 的标识符（由应用侧提取为整词）
CHINESE_WORDS = ("数据库", "连接池", "缓存", "策略", "组件", "指令", "文档", "配置")
CAMEL_WORDS = ("defineProps", "useState", "ipcRenderer")
SEPARATED_WORDS = ("v-model", "use_state", "Vue.js", "a.b.c", "my-component")
IDENTIFIER_WORDS = CAMEL_WORDS + SEPARATED_WORDS
VOCAB = CHINESE_WORDS + IDENTIFIER_WORDS

words = st.sampled_from(VOCAB)
# 每个 Child_Chunk 由 1–6 个词用空格连接（词可重复，从而产生不同的词频）
chunk_texts = st.lists(words, min_size=1, max_size=6).map(" ".join)
# 语料：1–2 篇文档，每篇 1–6 个 Child_Chunk，总数十几行以内
corpora = st.lists(st.lists(chunk_texts, min_size=1, max_size=6), min_size=1, max_size=2)
limits = st.integers(min_value=1, max_value=8)


def _vec(i: int) -> list[float]:
    v = [0.0] * DIM
    v[i % DIM] = 1.0
    return v


def _recase(term: str, mode: int) -> str:
    return (term.lower, term.upper, term.title, term.swapcase)[mode % 4]()


@dataclass(frozen=True)
class Chunk:
    id: int
    content: str

    def contains(self, term: str) -> bool:
        """按原文空白切分、小写比较：与被测 SQL 无关的独立判定。"""
        return term.lower() in {w.lower() for w in self.content.split()}


async def ingest_corpus(conn: psycopg.AsyncConnection, corpus: list[list[str]]) -> list[Chunk]:
    """每篇文档一个 Parent，其下每条内容一个 Child_Chunk；返回全部 Child 的标识与内容。"""
    chunks: list[Chunk] = []
    for d, contents in enumerate(corpus):
        children: list[ChildChunkPlan] = []
        pos = 0
        for seq, content in enumerate(contents, start=1):
            children.append(ChildChunkPlan(seq=seq, content=content, start=pos, end=pos + len(content)))
            pos += len(content)
        parent = ParentChunkPlan(seq=1, content="".join(contents), start=0, end=pos, children=tuple(children))
        plan = ChunkPlan(parents=(parent,))
        result = await ingest_document(
            conn,
            NewDocument(
                source_url=f"https://p16.example.com/doc/{d}",
                source_site="p16.example.com",
                topic="前端",
                ingest_batch=INITIAL_BATCH,
                crawled_at=datetime(2025, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
                content_hash="a" * 64,
                simhash=1,
                markdown=plan.full_text(),
                plan=plan,
                embeddings=[_vec(d * 16 + i) for i in range(len(contents))],
            ),
        )
        cur = await conn.execute(
            "SELECT id, content FROM child_chunks WHERE document_id = %s ORDER BY seq", (result.document_id,)
        )
        chunks.extend(Chunk(int(i), c) for i, c in await cur.fetchall())
    return chunks


def check_recall(hits: list[Bm25Hit], matching: set[int], limit: int) -> None:
    ids = [h.id for h in hits]
    assert len(ids) == len(set(ids))  # 不重复
    if len(matching) <= limit:
        assert set(ids) == matching, "匹配数不超过 N：必须返回全部匹配的 Child_Chunk"
    else:
        assert len(ids) == limit, "匹配数超过 N：结果恰含 N 条"
        assert set(ids) <= matching, "结果中的每条都必须包含该词项"


_SETTINGS = settings(
    deadline=None,
    max_examples=40,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


@_SETTINGS
@given(corpus=corpora, data=st.data(), limit=limits)
def test_p16_single_term_recall(corpus: list[list[str]], data: st.DataObject, limit: int) -> None:
    """语料中出现的任一词项：匹配数 ≤ N 时返回全部匹配；> N 时恰含 N 条且每条都包含该词项。

    **Validates: Requirements 9.2**
    """

    async def body() -> None:
        async with isolated_conn(_DSN[0]) as conn, rollback_scope(conn):
            chunks = await ingest_corpus(conn, corpus)
            present = sorted({w for c in chunks for w in VOCAB if c.contains(w)})
            term = data.draw(st.sampled_from(present), label="term")
            matching = {c.id for c in chunks if c.contains(term)}
            assert matching  # 词项取自语料，至少命中一条
            check_recall(await bm25_search(conn, term, limit), matching, limit)

    run_async(body())


@_SETTINGS
@given(corpus=corpora, data=st.data(), limit=limits, mode=st.integers(min_value=0, max_value=3))
def test_p16_identifier_case_insensitive(
    corpus: list[list[str]], data: st.DataObject, limit: int, mode: int
) -> None:
    """标识符大小写不同的查询得到相同结果（命中与分数一致），且仍满足召回性质。

    **Validates: Requirements 9.2**
    """

    async def body() -> None:
        async with isolated_conn(_DSN[0]) as conn, rollback_scope(conn):
            chunks = await ingest_corpus(conn, corpus)
            present = sorted({w for c in chunks for w in IDENTIFIER_WORDS if c.contains(w)})
            if not present:
                return  # 本语料没有标识符可查（assume 会让健康检查过于苛刻）
            term = data.draw(st.sampled_from(present), label="identifier")
            matching = {c.id for c in chunks if c.contains(term)}
            baseline = await bm25_search(conn, term.lower(), limit)
            variant = await bm25_search(conn, _recase(term, mode), limit)
            assert variant == baseline
            check_recall(variant, matching, limit)

    run_async(body())


@_SETTINGS
@given(corpus=corpora, data=st.data(), limit=limits)
def test_p16_multi_term_recall(corpus: list[list[str]], data: st.DataObject, limit: int) -> None:
    """多词项查询（词项之间为“或”）：匹配并集 ≤ N 时返回全部，> N 时恰含 N 条且每条至少含其中一个词项。

    **Validates: Requirements 9.2**
    """

    async def body() -> None:
        async with isolated_conn(_DSN[0]) as conn, rollback_scope(conn):
            chunks = await ingest_corpus(conn, corpus)
            present = sorted({w for c in chunks for w in VOCAB if c.contains(w)})
            terms = data.draw(st.lists(st.sampled_from(present), min_size=1, max_size=3, unique=True), label="terms")
            matching = {c.id for c in chunks if any(c.contains(t) for t in terms)}
            check_recall(await bm25_search(conn, " ".join(terms), limit), matching, limit)

    run_async(body())
