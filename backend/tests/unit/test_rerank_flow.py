"""Rerank 流程的单元测试（需求 10.1、10.2、10.3、10.4）。"""
from __future__ import annotations

from collections.abc import Sequence

import pytest

from app.retrieval.rerank_flow import (
    filter_by_threshold,
    rank_by_fusion,
    rerank_and_select,
    rerank_children,
    take_top_k,
)
from app.retrieval.types import FusedCandidate, RankedChild


class FakeReranker:
    """按文本查表打分的假 Reranker，并记录调用参数。"""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        return [self.scores[t] for t in texts]


def cand(i: int, fused: float = 0.0) -> FusedCandidate:
    return FusedCandidate(id=i, content=f"t{i}", fused_score=fused)


def test_uses_original_query_and_all_candidate_texts() -> None:
    reranker = FakeReranker({"t1": 0.1, "t2": 0.9})
    rerank_children("原始问题", [cand(1), cand(2)], reranker)
    assert reranker.calls == [("原始问题", ["t1", "t2"])]


def test_sorted_descending_and_set_preserved() -> None:
    reranker = FakeReranker({"t1": 0.2, "t2": 0.9, "t3": 0.5})
    ranked = rerank_children("q", [cand(1), cand(2), cand(3)], reranker)
    assert [r.id for r in ranked] == [2, 3, 1]
    assert [r.score for r in ranked] == [0.9, 0.5, 0.2]


def test_ties_keep_fusion_order() -> None:
    reranker = FakeReranker({"t5": 0.5, "t3": 0.5, "t9": 0.5, "t1": 0.8})
    ranked = rerank_children("q", [cand(5), cand(3), cand(9), cand(1)], reranker)
    assert [r.id for r in ranked] == [1, 5, 3, 9]


def test_empty_candidates_do_not_call_reranker() -> None:
    reranker = FakeReranker({})
    assert rerank_children("q", [], reranker) == []
    assert reranker.calls == []


def test_score_count_mismatch_and_non_finite_raise() -> None:
    class Short:
        def score(self, query: str, texts: Sequence[str]) -> list[float]:
            return [0.1]

    class NaN:
        def score(self, query: str, texts: Sequence[str]) -> list[float]:
            return [float("nan")] * len(texts)

    with pytest.raises(ValueError):
        rerank_children("q", [cand(1), cand(2)], Short())
    with pytest.raises(ValueError):
        rerank_children("q", [cand(1)], NaN())


def test_duplicate_candidate_ids_rejected() -> None:
    with pytest.raises(ValueError):
        rerank_children("q", [cand(1), cand(1)], FakeReranker({"t1": 0.1}))


def test_reranker_exception_propagates() -> None:
    class Boom:
        def score(self, query: str, texts: Sequence[str]) -> list[float]:
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        rerank_children("q", [cand(1)], Boom())


def _ranked(*scores: float) -> list[RankedChild]:
    return [RankedChild(id=i, content="", score=s) for i, s in enumerate(scores, start=1)]


def test_threshold_strictly_less_dropped_equal_kept() -> None:
    kept = filter_by_threshold(_ranked(0.9, 0.5, 0.4999), 0.5)
    assert [r.id for r in kept] == [1, 2]


def test_threshold_none_keeps_all() -> None:
    assert len(filter_by_threshold(_ranked(0.9, 0.0, 0.0), None)) == 3


def test_threshold_zero_keeps_zero_scores() -> None:
    assert len(filter_by_threshold(_ranked(0.1, 0.0), 0.0)) == 2


def test_take_top_k() -> None:
    ranked = _ranked(*[1 - i / 100 for i in range(8)])
    assert [r.id for r in take_top_k(ranked, 3)] == [1, 2, 3]
    assert len(take_top_k(ranked)) == 5  # 默认 K=5
    assert len(take_top_k(ranked[:2], 5)) == 2  # 不足 K 取全部


@pytest.mark.parametrize("k", [0, 21, -1])
def test_invalid_k_rejected(k: int) -> None:
    with pytest.raises(ValueError):
        take_top_k(_ranked(0.5), k)


def test_rerank_and_select_threshold_then_top_k() -> None:
    reranker = FakeReranker({"t1": 0.9, "t2": 0.8, "t3": 0.7, "t4": 0.1})
    out = rerank_and_select(
        "q", [cand(i) for i in (1, 2, 3, 4)], reranker, threshold=0.5, k=2
    )
    assert [r.id for r in out] == [1, 2]
    out = rerank_and_select("q", [cand(4)], reranker, threshold=0.5, k=2)
    assert out == []


def test_rank_by_fusion_skips_threshold_and_uses_fused_score() -> None:
    cands = [cand(7, 0.03), cand(2, 0.02), cand(5, 0.01)]
    out = rank_by_fusion(cands, 2)
    assert [(r.id, r.score) for r in out] == [(7, 0.03), (2, 0.02)]
