"""属性 14：RRF 融合的集合、长度与顺序（任务 8.4）。
**Validates: Requirements 9.3, 9.4**
被测对象：``app.retrieval.rrf.rrf_fuse`` / ``Fused``。
预期结果由本文件内独立编写的预言函数给出（Fraction 精确值 + fsum）。
"""
from __future__ import annotations

import math
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.retrieval.rrf import rrf_fuse

_ROUTES = ("bm25", "dense")


@st.composite
def _fusion_inputs(draw):
    """生成 (lists, n, query_count, k)：1–3 个查询，每路可缺失，每路截到前 N 条。"""
    n = draw(st.integers(min_value=1, max_value=100))
    query_count = draw(st.integers(min_value=1, max_value=3))
    k = draw(st.integers(min_value=0, max_value=200))
    id_pool = st.integers(min_value=0, max_value=60)
    lists: dict[tuple[int, str], list[int]] = {}
    for q in range(query_count):
        for route in _ROUTES:
            if draw(st.booleans()):  # 该路缺失
                continue
            raw = draw(st.lists(id_pool, min_size=0, max_size=n + 20))
            lists[(q, route)] = raw[:n]  # 每路截到前 N 条（可含重复标识）
    return lists, n, query_count, k


def _oracle_terms(ids, k):
    """独立预言：同一列表内重复只计首次名次，名次从 1 开始。"""
    first_rank: dict[int, int] = {}
    for cid in ids:
        if cid not in first_rank:
            first_rank[cid] = len(first_rank) + 1
    return {cid: Fraction(1, k + r) for cid, r in first_rank.items()}


# Feature: knowledge-agent-app, Property 14: RRF 融合的集合、长度与顺序
@settings(max_examples=200, deadline=None)
@given(data=_fusion_inputs())
def test_rrf_set_length_order_score_hits(data):
    lists, n, query_count, k = data
    result = rrf_fuse(lists, k)

    # 预言
    exact: dict[int, Fraction] = {}
    float_terms: dict[int, list[float]] = {}
    expect_hits: dict[int, set[tuple[int, str]]] = {}
    for key, ids in lists.items():
        for cid, term in _oracle_terms(ids, k).items():
            exact[cid] = exact.get(cid, Fraction(0)) + term
            float_terms.setdefault(cid, []).append(1.0 / (k + (_rank(ids, cid))))
            expect_hits.setdefault(cid, set()).add(key)

    ids_out = [f.id for f in result]

    # 集合 == 并集，无重复
    union = {cid for ids in lists.values() for cid in ids}
    assert len(ids_out) == len(set(ids_out))
    assert set(ids_out) == union

    # 长度上界：≤ 输入列表长度之和 ≤ 查询数 × 2 × N
    assert len(result) <= sum(len(v) for v in lists.values())
    assert len(result) <= query_count * 2 * n

    # 分数 == Σ 1/(k+rank)
    for f in result:
        assert math.isclose(f.score, float(exact[f.id]), rel_tol=1e-12, abs_tol=0.0)
        assert f.score == math.fsum(float_terms[f.id])

    # 顺序：按 (-分数, id) 排列，同分按 id 升序
    keys = [(-f.score, f.id) for f in result]
    assert keys == sorted(keys)
    for a, b in zip(result, result[1:]):
        assert a.score > b.score or (a.score == b.score and a.id < b.id)

    # hits：与输入一致且升序
    for f in result:
        assert set(f.hits) == expect_hits[f.id]
        assert len(f.hits) == len(set(f.hits))
        assert list(f.hits) == sorted(f.hits)


def _rank(ids, cid):
    """cid 在 ids 中去重后的首次名次（从 1 开始）。"""
    seen: list[int] = []
    for x in ids:
        if x not in seen:
            seen.append(x)
    return seen.index(cid) + 1


def test_empty_input_returns_empty():
    assert rrf_fuse({}) == []
    assert rrf_fuse({(0, "bm25"): [], (0, "dense"): []}) == []


@given(k=st.integers(max_value=-1, min_value=-1000))
@settings(max_examples=100, deadline=None)
def test_negative_k_raises_value_error(k):
    with pytest.raises(ValueError):
        rrf_fuse({(0, "bm25"): [1, 2]}, k)


def test_tie_broken_by_id_ascending_example():
    # 两路各自把 7、3 排在第 1 位：分数相同，按 id 升序
    result = rrf_fuse({(0, "bm25"): [7], (0, "dense"): [3]})
    assert [f.id for f in result] == [3, 7]
    assert result[0].score == result[1].score
