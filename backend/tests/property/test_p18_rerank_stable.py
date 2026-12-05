"""属性 18：Rerank 排序保持集合并保持稳定（任务 8.9）。
**Validates: Requirements 10.1, 10.4**
被测对象：``app.retrieval.rerank_flow.rerank_children``。
预期结果由本文件内独立编写的预言（按 (-分数, 输入下标) 排序）给出。
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.retrieval.rerank_flow import rerank_children
from app.retrieval.types import FusedCandidate

# --------------------------------------------------------------------------- 假 Reranker


class RecordingReranker:
    """按文本查分数表返回分数，并记录每次调用的参数。"""

    def __init__(self, scores: list[float]) -> None:
        self._scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        return list(self._scores)


class HashReranker:
    """按 (查询, 文本) 的哈希映射到少量取值，制造大量同分。"""

    def __init__(self, buckets: int) -> None:
        self.buckets = buckets
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        out: list[float] = []
        for t in texts:
            digest = hashlib.sha256(f"{query}\x00{t}".encode()).digest()
            out.append(float(digest[0] % self.buckets) / 2.0)
        return out


class RaisingReranker:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        raise self.exc


# --------------------------------------------------------------------------- 生成策略

_finite = st.floats(min_value=-50, max_value=50, allow_nan=False, allow_infinity=False)
# 取值集中在少量离散点上以制造大量同分（含 0.0 与 -0.0）
_tied_score = st.sampled_from([-1.0, -0.0, 0.0, 0.5, 1.0, 2.5])
_score = st.one_of(_tied_score, _tied_score, _finite)

_text = st.text(alphabet=list("abc 中文"), min_size=0, max_size=6)
_query = st.text(min_size=1, max_size=12)


@st.composite
def _candidates(draw, min_size: int = 1, max_size: int = 30) -> list[FusedCandidate]:
    ids = draw(
        st.lists(
            st.integers(min_value=1, max_value=10_000),
            min_size=min_size,
            max_size=max_size,
            unique=True,
        )
    )
    out: list[FusedCandidate] = []
    for cid in ids:
        out.append(
            FusedCandidate(
                id=cid,
                content=draw(_text),
                fused_score=draw(_finite),
                hits=((draw(st.integers(0, 2)), draw(st.sampled_from(["vec", "bm25"]))),),
            )
        )
    return out


@st.composite
def _cands_with_scores(draw):
    cands = draw(_candidates())
    scores = draw(st.lists(_score, min_size=len(cands), max_size=len(cands)))
    return cands, scores


# --------------------------------------------------------------------------- 属性


# Feature: knowledge-agent-app, Property 18: Rerank 排序保持集合并保持稳定
@settings(max_examples=200, deadline=None)
@given(data=_cands_with_scores(), query=_query)
def test_rerank_preserves_set_and_is_stable(data, query: str) -> None:
    cands, scores = data
    reranker = RecordingReranker(scores)

    out = rerank_children(query, cands, reranker)

    # 集合相同：数量相同、无新增、无遗漏、无重复
    assert len(out) == len(cands)
    out_ids = [r.id for r in out]
    assert len(set(out_ids)) == len(out_ids)
    assert set(out_ids) == {c.id for c in cands}

    # 每个输出携带的分数/内容/融合信息与其输入对应
    by_id = {c.id: (c, s) for c, s in zip(cands, scores, strict=True)}
    for r in out:
        c, s = by_id[r.id]
        assert r.score == s
        assert r.content == c.content
        assert r.fused_score == c.fused_score
        assert r.hits == c.hits

    # 分数非递增
    assert all(a.score >= b.score for a, b in zip(out, out[1:], strict=False))

    # 稳定：同分元素保持输入相对顺序（预言：按 (-分数, 输入下标) 排序）
    expected = [
        cands[i].id for i in sorted(range(len(cands)), key=lambda i: (-scores[i], i))
    ]
    assert out_ids == expected
    pos = {c.id: i for i, c in enumerate(cands)}
    for a, b in zip(out, out[1:], strict=False):
        if a.score == b.score:
            assert pos[a.id] < pos[b.id]

    # 以原始问题为查询，文本顺序与候选顺序一致，且只调用一次
    assert reranker.calls == [(query, [c.content for c in cands])]


# Feature: knowledge-agent-app, Property 18: Rerank 排序保持集合并保持稳定
@settings(max_examples=150, deadline=None)
@given(
    cands=_candidates(max_size=40),
    query=_query,
    buckets=st.integers(min_value=1, max_value=4),
)
def test_rerank_with_hash_scorer_many_ties(cands, query: str, buckets: int) -> None:
    reranker = HashReranker(buckets)
    out = rerank_children(query, cands, reranker)

    scores = reranker.score(query, [c.content for c in cands])
    expected = [
        cands[i].id for i in sorted(range(len(cands)), key=lambda i: (-scores[i], i))
    ]
    assert [r.id for r in out] == expected
    assert sorted(r.id for r in out) == sorted(c.id for c in cands)
    assert all(a.score >= b.score for a, b in zip(out, out[1:], strict=False))


# Feature: knowledge-agent-app, Property 18: Rerank 排序保持集合并保持稳定
@settings(max_examples=100, deadline=None)
@given(query=_query)
def test_rerank_empty_candidates_returns_empty_without_calling(query: str) -> None:
    reranker = RecordingReranker([])
    assert rerank_children(query, [], reranker) == []
    assert reranker.calls == []


# Feature: knowledge-agent-app, Property 18: Rerank 排序保持集合并保持稳定
@settings(max_examples=100, deadline=None)
@given(cands=_candidates(min_size=1, max_size=15), query=_query, data=st.data())
def test_rerank_duplicate_ids_raise_value_error(cands, query: str, data) -> None:
    idx = data.draw(st.integers(0, len(cands) - 1))
    dup = FusedCandidate(id=cands[idx].id, content="dup", fused_score=0.0)
    dup_pos = data.draw(st.integers(0, len(cands)))
    with_dup = [*cands[:dup_pos], dup, *cands[dup_pos:]]
    reranker = RecordingReranker([0.0] * len(with_dup))

    with pytest.raises(ValueError):
        rerank_children(query, with_dup, reranker)


# Feature: knowledge-agent-app, Property 18: Rerank 排序保持集合并保持稳定
@settings(max_examples=100, deadline=None)
@given(
    cands=_candidates(max_size=15),
    query=_query,
    wrong_len=st.integers(min_value=0, max_value=40),
    fill=_finite,
)
def test_rerank_score_count_mismatch_raises_value_error(
    cands, query: str, wrong_len: int, fill: float
) -> None:
    if wrong_len == len(cands):
        wrong_len += 1
    reranker = RecordingReranker([fill] * wrong_len)
    with pytest.raises(ValueError):
        rerank_children(query, cands, reranker)


# Feature: knowledge-agent-app, Property 18: Rerank 排序保持集合并保持稳定
@settings(max_examples=100, deadline=None)
@given(
    data=_cands_with_scores(),
    query=_query,
    bad=st.sampled_from([math.nan, math.inf, -math.inf]),
    where=st.integers(min_value=0, max_value=10_000),
)
def test_rerank_non_finite_score_raises_value_error(data, query: str, bad: float, where: int) -> None:
    cands, scores = data
    scores = list(scores)
    scores[where % len(scores)] = bad
    reranker = RecordingReranker(scores)
    with pytest.raises(ValueError):
        rerank_children(query, cands, reranker)


class _Boom(Exception):
    pass


# Feature: knowledge-agent-app, Property 18: Rerank 排序保持集合并保持稳定
@settings(max_examples=100, deadline=None)
@given(
    cands=_candidates(max_size=10),
    query=_query,
    exc=st.sampled_from(
        [_Boom("x"), TimeoutError("t"), RuntimeError("r"), ValueError("v"), OSError("o")]
    ),
)
def test_rerank_propagates_reranker_exception_unchanged(cands, query: str, exc: Exception) -> None:
    with pytest.raises(type(exc)) as info:
        rerank_children(query, cands, RaisingReranker(exc))
    assert info.value is exc
