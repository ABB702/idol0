"""RRF 融合的单元测试（需求 9.3、9.4、9.5）。"""
from __future__ import annotations

import math

import pytest

from app.retrieval.rrf import Fused, rrf_fuse


def test_empty_input_returns_empty_list() -> None:
    assert rrf_fuse({}) == []
    assert rrf_fuse({(0, "bm25"): [], (0, "dense"): []}) == []


def test_score_is_sum_of_reciprocal_ranks() -> None:
    result = rrf_fuse({(0, "bm25"): [1, 2], (0, "dense"): [2, 3]}, k=60)
    by_id = {f.id: f for f in result}
    assert by_id[1].score == pytest.approx(1 / 61)
    assert by_id[2].score == pytest.approx(math.fsum([1 / 62, 1 / 61]))
    assert by_id[3].score == pytest.approx(1 / 62)
    assert [f.id for f in result] == [2, 1, 3]


def test_tie_broken_by_id_ascending() -> None:
    result = rrf_fuse({(0, "bm25"): [9], (0, "dense"): [3]})
    assert [f.id for f in result] == [3, 9]
    assert result[0].score == result[1].score


def test_union_without_duplicates_and_length_bound() -> None:
    lists = {
        (0, "bm25"): [1, 2, 3],
        (0, "dense"): [3, 4, 5],
        (1, "bm25"): [1, 5, 6],
    }
    result = rrf_fuse(lists)
    ids = [f.id for f in result]
    assert len(ids) == len(set(ids))
    assert set(ids) == {1, 2, 3, 4, 5, 6}
    assert len(ids) <= sum(len(v) for v in lists.values())


def test_hits_record_queries_and_routes_sorted() -> None:
    result = rrf_fuse({(1, "dense"): [7], (0, "bm25"): [7], (1, "bm25"): [7]})
    assert len(result) == 1
    f = result[0]
    assert f.hits == ((0, "bm25"), (1, "bm25"), (1, "dense"))
    assert f.query_indices == (0, 1)
    assert f.routes == ("bm25", "dense")


def test_duplicate_id_within_list_counts_first_occurrence_only() -> None:
    result = rrf_fuse({(0, "bm25"): [5, 5, 6]}, k=60)
    by_id = {f.id: f for f in result}
    assert by_id[5].score == pytest.approx(1 / 61)
    # 重复项不占用名次，6 排第 2
    assert by_id[6].score == pytest.approx(1 / 62)


def test_input_key_order_does_not_change_result() -> None:
    a = {(0, "bm25"): [1, 2, 3, 4], (0, "dense"): [4, 3, 9, 1], (1, "bm25"): [2, 9]}
    b = {key: a[key] for key in reversed(list(a))}
    swapped = {(q, "dense" if r == "bm25" else "bm25"): v for (q, r), v in a.items()}
    c = {(q, "bm25" if r == "dense" else "dense"): v for (q, r), v in b.items()}
    r_a = rrf_fuse(a)
    assert rrf_fuse(b) == r_a  # 仅键顺序不同：完全相同（含分数位级一致）
    # 交换两路标签后，候选集合、分数与顺序不变（hits 的检索路标签相应互换）
    r_s = rrf_fuse(swapped)
    assert [(f.id, f.score) for f in r_s] == [(f.id, f.score) for f in r_a]
    assert [(f.id, f.score) for f in rrf_fuse(c)] == [(f.id, f.score) for f in r_a]


def test_returns_fused_dataclass() -> None:
    (f,) = rrf_fuse({(0, "bm25"): [1]})
    assert isinstance(f, Fused)


def test_negative_k_rejected() -> None:
    with pytest.raises(ValueError):
        rrf_fuse({(0, "bm25"): [1]}, k=-1)
