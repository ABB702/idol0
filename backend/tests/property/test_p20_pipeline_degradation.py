"""属性 20：检索管线降级是全函数（任务 8.15）。
**Validates: Requirements 4.8, 8.3, 9.6, 9.7, 10.5, 10.6, 10.7, 19.6, 21.15, 21.16**

# Feature: knowledge-agent-app, Property 20: 检索管线降级是全函数

被测对象：``app.retrieval.pipeline.RetrievalPipeline``（配真实的 ``HybridRetriever``、RRF、rerank 流程与
父块回溯，仅把改写器、检索函数、嵌入器、Reranker 与数据库读取换成注入的假件）。

故障取值：每个查询的 BM25 路 / 稠密路（成功有结果、成功无结果、失败、超时）、嵌入模型未就绪、改写失败、
rerank 失败 / 超时 / 模型未就绪、知识库不可访问、阈值过滤掉全部子块。预期结果由本文件内独立编写的
预言给出。
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from app.agents.rewriter import RewriteResult
from app.models.errors import ModelNotReady
from app.retrieval.backtrack import ParentRecord
from app.retrieval.bm25 import Bm25Hit, Bm25Unavailable
from app.retrieval.dense import DenseHit
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.pipeline import PipelineConfig, RetrievalPipeline
from app.retrieval.query_assembly import QueryItem
from app.trace import TraceRecorder

ORIGINAL = "原始问题"
CORPUS = list(range(1, 31))  # Child_Chunk 标识
THRESHOLD_ALL_DROPPED = 0.95  # 假 Reranker 的分数不超过 0.9


def _score(child_id: int) -> float:
    return (child_id % 10) / 10.0


class FakeReranker:
    def __init__(self, mode: str) -> None:
        self.mode = mode

    def score(self, query: str, texts: list[str]) -> list[float]:
        if self.mode == "fail":
            raise RuntimeError("rerank 推理失败")
        if self.mode == "not_ready":
            raise ModelNotReady("bge-reranker-v2-m3")
        if self.mode == "timeout":
            time.sleep(0.15)
        return [_score(int(t[1:])) for t in texts]  # 文本形如 "c12"


class FakeEmbedder:
    """查询向量只有 1 维：该查询在查询列表中的序号，供假稠密检索函数还原查询。"""

    def __init__(self, ready: bool, texts: list[str]) -> None:
        self.ready = ready
        self.texts = texts

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not self.ready:
            raise ModelNotReady("bge-m3")
        return [[float(self.texts.index(t))] for t in texts]


@asynccontextmanager
async def _connection():
    yield object()


# --------------------------------------------------------------------------- 故障组合

ROUTE_BEHAVIORS = ("ok", "empty", "fail", "timeout")
RERANK_MODES = ("ok", "fail", "timeout", "not_ready", "absent")


@st.composite
def scenarios(draw: st.DrawFn) -> dict[str, Any]:
    n_rewrites = draw(st.integers(min_value=0, max_value=2))
    n_queries = 1 + n_rewrites
    return {
        "n_rewrites": n_rewrites,
        "rewrite_fault": draw(st.sampled_from(("none", "degraded", "raises"))),
        "bm25": [draw(st.sampled_from(ROUTE_BEHAVIORS)) for _ in range(n_queries)],
        "dense": [draw(st.sampled_from(ROUTE_BEHAVIORS)) for _ in range(n_queries)],
        "embedding_ready": draw(st.booleans()),
        "rerank": draw(st.sampled_from(RERANK_MODES)),
        "kb_inaccessible": draw(st.booleans()),
        "parents_fetch_fails": draw(st.booleans()),
        "threshold": draw(st.sampled_from((None, 0.3, THRESHOLD_ALL_DROPPED))),
        "top_k": draw(st.integers(min_value=1, max_value=20)),
        "top_n": draw(st.integers(min_value=1, max_value=30)),
        "ids": draw(st.lists(st.sampled_from(CORPUS), min_size=1, max_size=12, unique=True)),
    }


def _route_ids(behavior: str, pool: list[int], offset: int, top_n: int) -> list[int] | None:
    """各路返回的标识（None 表示失败）。不同查询 / 路取不同切片，制造重叠与差异。"""
    if behavior in ("fail", "timeout"):
        return None
    if behavior == "empty":
        return []
    rotated = pool[offset % len(pool) :] + pool[: offset % len(pool)]
    return rotated[:top_n]


async def _run(sc: dict[str, Any]) -> tuple[Any, dict[str, int]]:
    calls = {"dense": 0}
    rewrites = [f"改写{i}" for i in range(sc["n_rewrites"])]
    texts = [ORIGINAL, *rewrites]
    pool: list[int] = sc["ids"]

    async def bm25_fn(conn: Any, query: str, n: int) -> list[Bm25Hit]:
        i = texts.index(query)
        behavior = sc["bm25"][i]
        if behavior == "timeout":
            raise TimeoutError
        if behavior == "fail":
            raise Bm25Unavailable()
        return [Bm25Hit(x, 1.0) for x in _route_ids(behavior, pool, i, n) or []]

    async def dense_fn(conn: Any, vector: Any, n: int) -> list[DenseHit]:
        calls["dense"] += 1
        i = int(vector[0])
        behavior = sc["dense"][i]
        if behavior == "timeout":
            raise TimeoutError
        if behavior == "fail":
            raise RuntimeError("稠密检索失败")
        return [DenseHit(x, 0.5) for x in _route_ids(behavior, pool, i + 1, n) or []]

    async def rewriter(query: str, history: Any) -> RewriteResult:
        fault = sc["rewrite_fault"]
        if fault == "raises":
            raise RuntimeError("改写器异常")
        if fault == "degraded":
            return RewriteResult([QueryItem(query, "original")], True, "timeout", "10 秒内未返回")
        return RewriteResult([QueryItem(query, "original"), *(QueryItem(r, "rewrite") for r in rewrites)])

    async def fetch_children(ids: list[int]) -> dict[int, str]:
        if sc["kb_inaccessible"]:
            raise ConnectionError("数据库不可达")
        return {i: f"c{i}" for i in ids}

    async def fetch_parents(ids: list[int]) -> dict[int, ParentRecord]:
        if sc["parents_fetch_fails"]:
            raise ConnectionError("数据库不可达")
        return {
            i: ParentRecord(
                parent_chunk_id=f"p{i // 3:03d}",
                document_id=f"d{i // 6}",
                title=f"文档{i // 6}",
                site="site",
                url=f"https://example.com/{i // 6}",
                content=f"父块{i // 3}",
            )
            for i in ids
        }

    retriever = HybridRetriever(
        _connection,
        FakeEmbedder(sc["embedding_ready"], texts),
        timeout=1.0,
        bm25_fn=bm25_fn,
        dense_fn=dense_fn,
    )
    reranker = None if sc["rerank"] == "absent" else FakeReranker(sc["rerank"])
    pipeline = RetrievalPipeline(
        rewriter=rewriter,
        retriever=retriever,
        reranker=reranker,
        fetch_children=fetch_children,
        fetch_parents=fetch_parents,
    )
    cfg = PipelineConfig(
        top_n=sc["top_n"],
        top_k=sc["top_k"],
        rerank_threshold=sc["threshold"],
        rerank_timeout=0.05,
    )
    recorder = TraceRecorder(None, "chat", "00000000-0000-0000-0000-000000000001")
    result = await pipeline.run(ORIGINAL, [], cfg, recorder)
    calls["steps"] = len(recorder.steps)  # type: ignore[assignment]
    return result, calls


def _route_succeeds(behavior: str) -> bool:
    return behavior in ("ok", "empty")


@settings(max_examples=150, deadline=None)
@given(scenarios())
def test_pipeline_degradation_is_total(sc: dict[str, Any]) -> None:
    result, calls = asyncio.run(_run(sc))

    n_queries = len(result.queries)
    # --- 查询列表：第 1 条恒为未经修改的原始问题
    assert result.queries[0] == QueryItem(ORIGINAL, "original")
    if sc["rewrite_fault"] != "none" or sc["n_rewrites"] == 0:
        assert n_queries == 1
    assert result.rewrite_degraded == (sc["rewrite_fault"] != "none")
    # 改写降级时只检索原始问题；用实际查询数确定哪些路参与
    used = n_queries

    # --- 嵌入模型未就绪：稠密路从不执行检索函数
    if not sc["embedding_ready"]:
        assert calls["dense"] == 0

    # --- 预言：各路是否成功
    bm25_ok = [_route_succeeds(b) for b in sc["bm25"][:used]]
    dense_ok = [sc["embedding_ready"] and _route_succeeds(b) for b in sc["dense"][:used]]
    any_route_ok = any(bm25_ok) or any(dense_ok)

    if not any_route_ok:
        assert result.status == "failed"
    else:
        # 融合候选是否为空：成功路是否有结果
        any_candidates = (
            any(ok and sc["bm25"][i] == "ok" for i, ok in enumerate(bm25_ok))
            or any(ok and sc["dense"][i] == "ok" for i, ok in enumerate(dense_ok))
        )
        if not any_candidates:
            assert result.status == "empty"
        elif sc["kb_inaccessible"]:
            assert result.status == "failed"
        else:
            _check_ranked_branch(sc, result)

    # --- 失败 / 空：上下文均为空；ok：上下文非空
    if result.status in ("failed", "empty"):
        assert result.parents == ()
    else:
        assert result.parents != ()
    assert (result.status == "failed") == (result.failure is not None)

    # --- 上下文结构：编号 1..m 连续，数量不超过 K
    numbers = [p.number for p in result.parents]
    assert numbers == list(range(1, len(numbers) + 1))
    assert len(result.parents) <= sc["top_k"]
    assert len(result.ranked) <= sc["top_k"]

    # --- 每个步骤都被记录（改写、检索、rerank、回溯）
    assert calls["steps"] == 4


def _check_ranked_branch(sc: dict[str, Any], result: Any) -> None:
    """有候选且知识库可访问：rerank 分支与父块回溯的预期。"""
    assert result.candidates, "有候选时 candidates 不应为空"
    candidate_ids = [c.id for c in result.candidates]
    assert len(set(candidate_ids)) == len(candidate_ids)

    if sc["rerank"] in ("ok",):
        assert result.rerank_mode == "rerank"
        assert result.rerank_failure is None
        scored = [c for c in result.candidates]
        threshold = sc["threshold"]
        survivors = [c for c in scored if threshold is None or not _score(c.id) < threshold]
        # 稳定降序：同分保持融合顺序
        expected = sorted(survivors, key=lambda c: -_score(c.id))[: sc["top_k"]]
        assert [r.id for r in result.ranked] == [c.id for c in expected]
        if not expected:
            assert result.status == "empty"
            return
    else:
        # 降级：跳过阈值过滤，融合顺序前 K 个子块（需求 10.5、21.16）
        assert result.rerank_mode == "fusion_fallback"
        assert result.rerank_failure
        assert [r.id for r in result.ranked] == candidate_ids[: sc["top_k"]]

    if sc["parents_fetch_fails"]:
        assert result.status == "failed"
    else:
        assert result.status == "ok"
