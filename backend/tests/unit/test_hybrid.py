"""Hybrid_Retriever（app.retrieval.hybrid）单元测试：并发、逐路失败隔离、超时、嵌入未就绪、全部失败。

检索函数与嵌入器均为假实现，不访问数据库、不加载模型。

**Validates: Requirements 9.1, 9.3, 9.6, 9.9, 21.15**
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

import pytest
from hypothesis import given, strategies as st

from app.models.errors import ModelNotReady
from app.retrieval.bm25 import Bm25Hit, Bm25Unavailable
from app.retrieval.dense import DenseHit
from app.retrieval.hybrid import (
    ROUTE_BM25,
    ROUTE_DENSE,
    SKIP_EMBEDDING_NOT_READY,
    HybridRetriever,
)
from app.retrieval.rrf import rrf_fuse


@asynccontextmanager
async def _fake_conn():
    yield None


class FakeEmbedder:
    """按查询返回占位向量；``behavior`` 可为 ``ModelNotReady`` / 其他异常实例。"""

    def __init__(self, behavior: BaseException | None = None) -> None:
        self.behavior = behavior
        self.calls: list[list[str]] = []

    def encode(self, texts):
        self.calls.append(list(texts))
        if self.behavior is not None:
            raise self.behavior
        return [[float(len(t))] for t in texts]


def _bm25_fn(table: dict[str, Any]):
    async def fn(conn, query, n):
        value = table[query]
        if isinstance(value, BaseException):
            raise value
        if value == "hang":
            await asyncio.sleep(30)
        return [Bm25Hit(i, 1.0) for i in value][:n]

    return fn


def _dense_fn(table: dict[str, Any]):
    async def fn(conn, vector, n):
        value = table[int(vector[0])]
        if isinstance(value, BaseException):
            raise value
        if value == "hang":
            await asyncio.sleep(30)
        return [DenseHit(i, 0.5) for i in value][:n]

    return fn


def _retriever(bm25: dict, dense: dict, embedder, **kw) -> HybridRetriever:
    return HybridRetriever(
        _fake_conn, embedder, bm25_fn=_bm25_fn(bm25), dense_fn=_dense_fn(dense), **kw
    )


async def test_both_routes_fused_across_queries() -> None:
    queries = ["aa", "bbb"]
    retriever = _retriever(
        {"aa": [1, 2], "bbb": [2, 3]},
        {len("aa"): [2, 4], len("bbb"): [5]},
        FakeEmbedder(),
    )
    result = await retriever.retrieve(queries, 10)
    expected = rrf_fuse(
        {(0, ROUTE_BM25): [1, 2], (1, ROUTE_BM25): [2, 3], (0, ROUTE_DENSE): [2, 4], (1, ROUTE_DENSE): [5]}
    )
    assert result.fused == expected
    assert {r.status for r in result.routes} == {"ok"}
    assert len(result.routes) == 4
    assert not result.all_failed


async def test_routes_run_concurrently() -> None:
    async def slow_bm25(conn, query, n):
        await asyncio.sleep(0.2)
        return [Bm25Hit(1, 1.0)]

    async def slow_dense(conn, vector, n):
        await asyncio.sleep(0.2)
        return [DenseHit(2, 1.0)]

    retriever = HybridRetriever(_fake_conn, FakeEmbedder(), bm25_fn=slow_bm25, dense_fn=slow_dense)
    started = time.monotonic()
    result = await retriever.retrieve(["a", "b", "c"], 5)
    assert time.monotonic() - started < 0.5  # 6 路串行需 1.2 秒
    assert len(result.succeeded) == 6


async def test_failed_route_is_logged_and_removed_from_fusion(caplog: pytest.LogCaptureFixture) -> None:
    retriever = _retriever({"问题": RuntimeError("boom")}, {len("问题"): [7, 8]}, FakeEmbedder())
    with caplog.at_level(logging.WARNING, logger="app.retrieval.hybrid"):
        result = await retriever.retrieve(["问题"], 5)
    assert [f.id for f in result.fused] == [7, 8]
    assert all(f.routes == (ROUTE_DENSE,) for f in result.fused)
    (failed,) = result.failed
    assert failed.route == ROUTE_BM25 and "boom" in (failed.reason or "")
    assert not result.all_failed
    record = next(r for r in caplog.records if "检索路失败" in r.getMessage())
    message = record.getMessage()
    assert "bm25" in message and "问题" in message and "boom" in message and "耗时" in message


async def test_route_timeout_isolated_per_route() -> None:
    retriever = _retriever({"q": [1]}, {1: "hang"}, FakeEmbedder(), timeout=0.1)
    result = await retriever.retrieve(["q"], 5)
    assert [f.id for f in result.fused] == [1]
    (failed,) = result.failed
    assert failed.route == ROUTE_DENSE and "超时" in (failed.reason or "")


async def test_embedding_not_ready_skips_dense_and_runs_bm25_only(caplog: pytest.LogCaptureFixture) -> None:
    embedder = FakeEmbedder(ModelNotReady("bge-m3"))
    retriever = _retriever({"q": [3, 4]}, {}, embedder)
    with caplog.at_level(logging.WARNING, logger="app.retrieval.hybrid"):
        result = await retriever.retrieve(["q"], 5)
    assert [f.id for f in result.fused] == [3, 4]
    skipped = [r for r in result.routes if r.status == "skipped"]
    assert [(r.route, r.reason) for r in skipped] == [(ROUTE_DENSE, SKIP_EMBEDDING_NOT_READY)]
    assert not result.failed and not result.all_failed
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]  # 跳过不是失败


async def test_missing_embedder_is_treated_as_not_ready() -> None:
    retriever = _retriever({"q": [1]}, {}, None)
    result = await retriever.retrieve(["q"], 5)
    assert [r.status for r in result.routes if r.route == ROUTE_DENSE] == ["skipped"]


async def test_embedding_error_fails_only_dense_route() -> None:
    retriever = _retriever({"q": [1]}, {}, FakeEmbedder(ValueError("向量异常")))
    result = await retriever.retrieve(["q"], 5)
    (failed,) = result.failed
    assert failed.route == ROUTE_DENSE
    assert [f.id for f in result.fused] == [1]


async def test_bm25_unavailable_fails_bm25_and_falls_back_to_dense() -> None:
    retriever = _retriever({"q": Bm25Unavailable()}, {1: [9]}, FakeEmbedder())
    result = await retriever.retrieve(["q"], 5)
    (failed,) = result.failed
    assert failed.route == ROUTE_BM25 and "pg_jieba" in (failed.reason or "")
    assert [f.id for f in result.fused] == [9]


async def test_all_routes_failed_and_bm25_failed_with_dense_skipped() -> None:
    both = await _retriever({"q": RuntimeError("x")}, {1: RuntimeError("y")}, FakeEmbedder()).retrieve(["q"], 5)
    assert both.all_failed and both.fused == []
    skipped = await _retriever({"q": Bm25Unavailable()}, {}, FakeEmbedder(ModelNotReady("m"))).retrieve(["q"], 5)
    assert skipped.all_failed and skipped.fused == []


async def test_empty_results_are_success_not_failure() -> None:
    result = await _retriever({"q": []}, {1: []}, FakeEmbedder()).retrieve(["q"], 5)
    assert result.fused == [] and not result.all_failed and len(result.succeeded) == 2


async def test_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        await _retriever({}, {}, None).retrieve(["q"], 0)
    with pytest.raises(ValueError):
        _retriever({}, {}, None, timeout=0)
    assert (await _retriever({}, {}, None).retrieve([], 5)).all_failed is False


# Feature: knowledge-agent-app, 逐路失败隔离：融合输入恰为成功路的并集（任务 8.13）
_FAULTS = st.sampled_from(["ok", "fail", "unavailable"])


@given(
    st.lists(
        st.tuples(_FAULTS, _FAULTS, st.lists(st.integers(1, 20), unique=True, max_size=6)),
        min_size=1,
        max_size=3,
    ),
    st.booleans(),
)
def test_fused_equals_rrf_of_successful_routes(spec, embedding_ready) -> None:
    queries = [f"q{i}" for i in range(len(spec))]
    bm25_table = {}
    dense_table = {}
    expected_lists = {}
    for i, (b, d, ids) in enumerate(spec):
        bm25_table[queries[i]] = {"ok": ids, "fail": RuntimeError("b"), "unavailable": Bm25Unavailable()}[b]
        dense_table[i] = {"ok": ids[::-1], "fail": RuntimeError("d"), "unavailable": RuntimeError("d")}[d]
        if b == "ok":
            expected_lists[(i, ROUTE_BM25)] = ids
        if d == "ok" and embedding_ready:
            expected_lists[(i, ROUTE_DENSE)] = ids[::-1]

    class IndexEmbedder:
        def encode(self, texts):
            if not embedding_ready:
                raise ModelNotReady("bge-m3")
            return [[float(queries.index(t))] for t in texts]

    retriever = _retriever(bm25_table, dense_table, IndexEmbedder())
    result = asyncio.run(retriever.retrieve(queries, 100))
    assert result.fused == rrf_fuse(expected_lists)
    assert result.all_failed == (not expected_lists)
