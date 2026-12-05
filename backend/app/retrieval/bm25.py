"""BM25 检索（pg_jieba 召回 + 库内 SQL 打分）。

对应需求 9.1、9.2 与设计 6.2：

- 查询词项 = 标识符（``tokens.split_identifiers``，小写）+ 库内
  ``to_tsvector('jiebacfg', <剔除标识符后的查询文本>)`` 的词项，二者与入库侧使用同一套规则；
- 候选召回走 ``child_chunks.tsv`` 的 GIN 索引（``tsv @@ $tsquery::tsquery``），tsquery 文本由
  ``tokens.build_tsquery`` 转义生成，只能经 ``::tsquery`` 类型转换使用；
- 打分为 Lucene 风格 IDF 的 BM25：``idf = ln(1 + (N - df + 0.5)/(df + 0.5))``，
  ``score = Σ idf × tf×(k1+1) / (tf + k1×(1 - b + b×dl/avgdl))``；
- 同分按 Child_Chunk 标识升序；匹配不足 N 条时返回全部匹配；词项为空返回空列表（不是失败）；
- pg_jieba 不可用（``jiebacfg`` 配置或扩展缺失）抛出 :class:`Bm25Unavailable`，由上层判 BM25 路失败（需求 9.9）。

函数在 ``conn.transaction()`` 内执行：连接上已有事务时退化为 SAVEPOINT，
因此 pg_jieba 不可用等失败不会让调用方的事务进入中止状态。
"""

from __future__ import annotations

import math
from typing import NamedTuple

import psycopg
from psycopg import errors as pg_errors

from app.retrieval.tokens import build_query_tsquery, split_identifiers

__all__ = ["DEFAULT_B", "DEFAULT_K1", "Bm25Hit", "Bm25Unavailable", "bm25_search", "query_terms"]

DEFAULT_K1 = 1.2
DEFAULT_B = 0.75

# jiebacfg 配置不存在 / 扩展库文件缺失或无法加载 / 扩展未就绪时库内会抛出的错误
_JIEBA_UNAVAILABLE_ERRORS = (
    pg_errors.UndefinedObject,
    pg_errors.UndefinedFile,
    pg_errors.UndefinedFunction,
    pg_errors.FeatureNotSupported,
    pg_errors.ObjectNotInPrerequisiteState,
)


class Bm25Unavailable(RuntimeError):
    """pg_jieba 不可用，BM25 路无法执行（需求 9.9）。"""

    def __init__(self, reason: str = "pg_jieba 扩展不可用") -> None:
        super().__init__(reason)
        self.reason = reason


class Bm25Hit(NamedTuple):
    """一条 BM25 命中：Child_Chunk 标识与 BM25 分数。"""

    id: int
    score: float


_JIEBA_TERMS_SQL = "SELECT lexeme FROM unnest(to_tsvector('jiebacfg', %(text)s))"

# 设计文档 6.2 的查询 SQL（命名参数版；各数值显式转 float8）。
_BM25_SQL = """
WITH stats AS (
  SELECT n_docs, total_len::float8 / NULLIF(n_docs, 0) AS avgdl
  FROM bm25_corpus_stats WHERE id = 1
), idf AS (
  SELECT t.term,
         ln(1 + (st.n_docs - s.df + 0.5) / (s.df + 0.5))::float8 AS idf
  FROM unnest(%(terms)s::text[]) AS t(term)
  JOIN bm25_term_stats s ON s.term = t.term
  CROSS JOIN stats st
), cand AS (
  SELECT c.id, c.tsv, c.doc_len
  FROM child_chunks c
  WHERE c.tsv @@ %(tsquery)s::tsquery
), tf AS (
  SELECT c.id, c.doc_len, u.lexeme AS term,
         COALESCE(cardinality(u.positions), 1) AS tf
  FROM cand c
  CROSS JOIN LATERAL unnest(c.tsv) AS u(lexeme, positions, weights)
  WHERE u.lexeme = ANY(%(terms)s::text[])
)
SELECT tf.id,
       SUM(idf.idf * (tf.tf * (%(k1)s::float8 + 1))
           / (tf.tf + %(k1)s::float8 * (1 - %(b)s::float8 + %(b)s::float8 * tf.doc_len / st.avgdl))) AS score
FROM tf
JOIN idf USING (term)
CROSS JOIN stats st
GROUP BY tf.id
ORDER BY score DESC, tf.id ASC
LIMIT %(limit)s
"""


async def query_terms(conn: psycopg.AsyncConnection, query: str) -> list[str]:
    """把查询文本转为 BM25 词项：标识符在前，库内 jieba 词项在后，去重保序。

    :raises Bm25Unavailable: pg_jieba 不可用。
    """
    split = split_identifiers(query)
    try:
        async with conn.transaction():
            cur = await conn.execute(_JIEBA_TERMS_SQL, {"text": split.residual})
            jieba_terms = [row[0] for row in await cur.fetchall()]
    except _JIEBA_UNAVAILABLE_ERRORS as exc:
        raise Bm25Unavailable(f"pg_jieba 扩展不可用：{type(exc).__name__}") from exc
    terms, _ = build_query_tsquery(split.identifiers, jieba_terms)
    return terms


async def bm25_search(
    conn: psycopg.AsyncConnection,
    query: str,
    limit: int,
    *,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
) -> list[Bm25Hit]:
    """对 ``query`` 执行 BM25 召回，返回按 ``(-score, id)`` 排序的前 ``limit`` 条命中。

    :param limit: 召回条数 N；小于 1 时返回空列表。
    :raises ValueError: ``k1`` 为负 / 非有限，或 ``b`` 不在 [0, 1]。
    :raises Bm25Unavailable: pg_jieba 不可用。
    """
    if not math.isfinite(k1) or k1 < 0:
        raise ValueError(f"k1 必须是非负有限数，实际为 {k1!r}")
    if not math.isfinite(b) or not 0.0 <= b <= 1.0:
        raise ValueError(f"b 必须在 [0, 1] 内，实际为 {b!r}")

    terms = await query_terms(conn, query)
    _, tsquery = build_query_tsquery(terms, ())
    if limit < 1 or not terms or not tsquery:
        return []

    async with conn.transaction():
        cur = await conn.execute(
            _BM25_SQL,
            {"terms": terms, "tsquery": tsquery, "k1": k1, "b": b, "limit": limit},
        )
        rows = await cur.fetchall()
    return [Bm25Hit(int(row[0]), float(row[1])) for row in rows]
