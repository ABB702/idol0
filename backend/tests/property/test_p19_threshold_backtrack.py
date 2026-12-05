"""属性 19：阈值过滤、取前 K 与父块回溯（任务 8.10）。
**Validates: Requirements 7.11, 10.2, 10.3, 11.1**
被测对象：``app.retrieval.rerank_flow``（``filter_by_threshold`` / ``take_top_k`` /
``rerank_and_select`` / ``rank_by_fusion``）与 ``app.retrieval.backtrack.backtrack_parents``
（纯函数，不连数据库）。预期结果由本文件内独立编写的预言函数给出。
"""
from __future__ import annotations

from collections.abc import Sequence

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.retrieval.backtrack import ParentRecord, backtrack_parents
from app.retrieval.rerank_flow import (
    filter_by_threshold,
    rank_by_fusion,
    rerank_and_select,
    take_top_k,
)
from app.retrieval.types import FusedCandidate, RankedChild

# --------------------------------------------------------------------------- 策略

# 小范围分数，让"等于阈值""同分"频繁出现
_scores = st.integers(min_value=-6, max_value=6).map(lambda n: n / 2)
_thresholds = st.none() | _scores
_ks = st.integers(min_value=1, max_value=20)


@st.composite
def _ranked_lists(draw, max_size: int = 30) -> list[RankedChild]:
    ids = draw(st.lists(st.integers(1, 10_000), unique=True, max_size=max_size))
    return [
        RankedChild(id=i, content=f"c{i}", score=draw(_scores), fused_score=draw(_scores))
        for i in ids
    ]


@st.composite
def _sorted_ranked_lists(draw, max_size: int = 30) -> list[RankedChild]:
    items = draw(_ranked_lists(max_size=max_size))
    return sorted(items, key=lambda r: -r.score)


@st.composite
def _fused_candidates(draw, max_size: int = 30) -> list[FusedCandidate]:
    ids = draw(st.lists(st.integers(1, 10_000), unique=True, max_size=max_size))
    return [FusedCandidate(id=i, content=f"c{i}", fused_score=draw(_scores)) for i in ids]


_PARENT_POOL = [f"p{n}" for n in range(6)] + ["p10", "pa", "pB"]


@st.composite
def _backtrack_cases(draw):
    """返回 (children, parent_of, budget_hint)。children 的分数可乱序、可同分。"""
    children = draw(_ranked_lists(max_size=20))
    contents = {
        pid: draw(st.text(alphabet="ab", min_size=0, max_size=12)) for pid in _PARENT_POOL
    }
    parent_of: dict[int, ParentRecord] = {}
    for child in children:
        if draw(st.integers(0, 9)) == 0:
            continue  # 约 10% 的子块在库中找不到 Parent
        pid = draw(st.sampled_from(_PARENT_POOL))
        parent_of[child.id] = ParentRecord(
            parent_chunk_id=pid,
            document_id=f"d-{pid}",
            title=f"t-{pid}",
            site="site",
            url=f"https://example.com/{pid}",
            content=contents[pid],
        )
    total = sum(len(r.content) for r in {r.parent_chunk_id: r for r in parent_of.values()}.values())
    budget = draw(st.integers(0, total + 5))
    return children, parent_of, budget


# --------------------------------------------------------------------------- 独立预言


def _oracle_filter(items: Sequence[RankedChild], threshold: float | None) -> list[RankedChild]:
    if threshold is None:
        return list(items)
    out = []
    for it in items:
        if it.score >= threshold:
            out.append(it)
    return out


def _oracle_backtrack(children, parent_of, budget):
    """独立实现：返回 (有序 Parent 列表[(pid, best)], kept_pids, dropped_pids, missing, first_exceeds)。"""
    best: dict[str, float] = {}
    missing: list[int] = []
    for c in children:
        rec = parent_of.get(c.id)
        if rec is None:
            missing.append(c.id)
            continue
        pid = rec.parent_chunk_id
        best[pid] = c.score if pid not in best else max(best[pid], c.score)
    ordered = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))
    sizes = {rec.parent_chunk_id: len(rec.content) for rec in parent_of.values()}

    kept: list[str] = []
    dropped: list[str] = []
    first_exceeds = False
    total = 0
    cut = False
    for idx, (pid, _) in enumerate(ordered):
        if idx == 0:
            kept.append(pid)
            total = sizes[pid]
            first_exceeds = sizes[pid] > budget
            continue
        if not cut and total + sizes[pid] <= budget:
            kept.append(pid)
            total += sizes[pid]
        else:
            cut = True
            dropped.append(pid)
    return ordered, kept, dropped, missing, first_exceeds


class _TableReranker:
    """按子块文本查表打分的确定性 Reranker。"""

    def __init__(self, table: dict[str, float]) -> None:
        self._table = table

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [self._table[t] for t in texts]


# --------------------------------------------------------------------------- 阈值过滤


# Feature: knowledge-agent-app, Property 19: 阈值过滤、取前 K 与父块回溯
@settings(max_examples=200, deadline=None)
@given(items=_ranked_lists(), threshold=_thresholds)
def test_threshold_filter_semantics(items, threshold):
    result = filter_by_threshold(items, threshold)
    if threshold is None:
        assert result == items
        return
    # 严格小于阈值丢弃，等于阈值保留，且保持相对顺序
    assert result == [it for it in items if it.score >= threshold]
    assert all(not (r.score < threshold) for r in result)
    dropped_ids = {it.id for it in items} - {r.id for r in result}
    assert all(it.score < threshold for it in items if it.id in dropped_ids)
    assert result == _oracle_filter(items, threshold)


# --------------------------------------------------------------------------- 取前 K


# Feature: knowledge-agent-app, Property 19: 阈值过滤、取前 K 与父块回溯
@settings(max_examples=200, deadline=None)
@given(items=_sorted_ranked_lists(), k=_ks)
def test_take_top_k(items, k):
    result = take_top_k(items, k)
    assert result == items[: min(k, len(items))]
    assert len(result) == min(k, len(items))
    if len(items) <= k:
        assert result == items  # 不足 K 取全部


# Feature: knowledge-agent-app, Property 19: 阈值过滤、取前 K 与父块回溯
@settings(max_examples=100, deadline=None)
@given(items=_ranked_lists(max_size=5), k=st.one_of(st.integers(max_value=0), st.integers(min_value=21)))
def test_take_top_k_out_of_range_raises(items, k):
    with pytest.raises(ValueError):
        take_top_k(items, k)
    with pytest.raises(ValueError):
        rank_by_fusion([], k)


# Feature: knowledge-agent-app, Property 19: 阈值过滤、取前 K 与父块回溯
@settings(max_examples=200, deadline=None)
@given(items=_sorted_ranked_lists(), k=_ks, threshold=_thresholds)
def test_threshold_then_top_k(items, k, threshold):
    result = take_top_k(filter_by_threshold(items, threshold), k)
    expected = [it for it in items if threshold is None or it.score >= threshold][:k]
    assert result == expected
    assert len(result) <= k
    assert all(threshold is None or r.score >= threshold for r in result)


# Feature: knowledge-agent-app, Property 19: 阈值过滤、取前 K 与父块回溯
@settings(max_examples=200, deadline=None)
@given(cands=_fused_candidates(), data=st.data(), k=_ks, threshold=_thresholds)
def test_rerank_and_select_composition(cands, data, k, threshold):
    table = {c.content: data.draw(_scores) for c in cands}
    selected = rerank_and_select(
        "q", cands, _TableReranker(table), threshold=threshold, k=k
    )
    # 预言：按分数降序稳定排序 → 阈值过滤 → 取前 K
    order = sorted(cands, key=lambda c: -table[c.content])
    expected_ids = [
        c.id for c in order if threshold is None or table[c.content] >= threshold
    ][:k]
    assert [r.id for r in selected] == expected_ids
    assert all(r.score == table[r.content] for r in selected)


# --------------------------------------------------------------------------- rerank 降级


# Feature: knowledge-agent-app, Property 19: 阈值过滤、取前 K 与父块回溯
@settings(max_examples=200, deadline=None)
@given(cands=_fused_candidates(), k=_ks)
def test_rank_by_fusion_skips_threshold_and_takes_first_k(cands, k):
    result = rank_by_fusion(cands, k)
    # 不做阈值过滤（即使融合分数为负也保留），取融合顺序前 K
    assert [r.id for r in result] == [c.id for c in cands[:k]]
    assert [r.score for r in result] == [c.fused_score for c in cands[:k]]
    assert len(result) == min(k, len(cands))


# --------------------------------------------------------------------------- 父块回溯


# Feature: knowledge-agent-app, Property 19: 阈值过滤、取前 K 与父块回溯
@settings(max_examples=300, deadline=None)
@given(case=_backtrack_cases())
def test_backtrack_structure_without_budget_pressure(case):
    children, parent_of, _ = case
    result = backtrack_parents(children, parent_of, context_char_budget=10**9)
    ordered, _kept, _dropped, missing, _fe = _oracle_backtrack(children, parent_of, 10**9)

    pids = [p.parent_chunk_id for p in result.parents]
    # Parent 去重，集合恰为命中子块所属 Parent 的集合
    assert len(pids) == len(set(pids))
    assert set(pids) == {parent_of[c.id].parent_chunk_id for c in children if c.id in parent_of}
    # Parent 数 ≤ 传入子块数（K）
    assert len(pids) <= len(children)
    # 按最高分降序，同分按 Parent 标识升序
    assert [(p.parent_chunk_id, p.best_score) for p in result.parents] == ordered
    # 编号 1..m 连续
    assert [p.number for p in result.parents] == list(range(1, len(pids) + 1))
    # 每个保留的子块（找得到 Parent 的）都映射到上下文中的某个 Parent
    by_pid = {p.parent_chunk_id: p for p in result.parents}
    for c in children:
        if c.id in parent_of:
            assert c.id in by_pid[parent_of[c.id].parent_chunk_id].hit_child_ids
    # hit_child_ids 按输入先后，且恰为映射到该 Parent 的子块
    for p in result.parents:
        assert list(p.hit_child_ids) == [
            c.id for c in children
            if c.id in parent_of and parent_of[c.id].parent_chunk_id == p.parent_chunk_id
        ]
    # 缺失 Parent 的子块计入 missing_child_ids
    assert list(result.missing_child_ids) == missing
    assert result.dropped_parent_ids == ()


# Feature: knowledge-agent-app, Property 19: 阈值过滤、取前 K 与父块回溯
@settings(max_examples=300, deadline=None)
@given(case=_backtrack_cases())
def test_backtrack_context_char_budget(case):
    children, parent_of, budget = case
    result = backtrack_parents(children, parent_of, context_char_budget=budget)
    ordered, kept, dropped, missing, first_exceeds = _oracle_backtrack(children, parent_of, budget)

    # 保留的是排名前缀：从最低排名起整块舍弃
    assert [p.parent_chunk_id for p in result.parents] == kept
    assert list(result.dropped_parent_ids) == dropped
    assert [p.parent_chunk_id for p in result.parents] + list(result.dropped_parent_ids) == [
        pid for pid, _ in ordered
    ]
    assert [p.number for p in result.parents] == list(range(1, len(kept) + 1))
    assert list(result.missing_child_ids) == missing
    assert result.first_exceeds_budget == first_exceeds

    # 至少保留第一名（只要有可用 Parent）
    if ordered:
        assert len(result.parents) >= 1
        assert result.parents[0].parent_chunk_id == ordered[0][0]
    else:
        assert result.parents == ()
        assert result.dropped_parent_ids == ()
        assert result.first_exceeds_budget is False

    total = sum(len(p.content) for p in result.parents)
    if first_exceeds:
        # 第一名超预算：整块保留（不截断），且没有其他 Parent 被保留
        assert len(result.parents) == 1
        assert result.parents[0].content == parent_of[
            next(c.id for c in children if c.id in parent_of
                 and parent_of[c.id].parent_chunk_id == ordered[0][0])
        ].content
    else:
        assert total <= budget
    # 被舍弃的 Parent 加入后必然超预算（第一个被舍弃者）
    if dropped:
        sizes = {rec.parent_chunk_id: len(rec.content) for rec in parent_of.values()}
        assert total + sizes[dropped[0]] > budget


# Feature: knowledge-agent-app, Property 19: 阈值过滤、取前 K 与父块回溯
@settings(max_examples=200, deadline=None)
@given(
    cands=_fused_candidates(max_size=25),
    data=st.data(),
    k=_ks,
    threshold=_thresholds,
)
def test_pipeline_filter_top_k_then_backtrack(cands, data, k, threshold):
    """端到端（纯函数）：rerank → 阈值 → 前 K → 回溯，Parent 数 ≤ K 且集合正确。"""
    table = {c.content: data.draw(_scores) for c in cands}
    selected = rerank_and_select("q", cands, _TableReranker(table), threshold=threshold, k=k)
    parent_of = {
        c.id: ParentRecord(
            parent_chunk_id=data.draw(st.sampled_from(_PARENT_POOL)),
            document_id="d",
            title=None,
            site="s",
            url="u",
            content="x",
        )
        for c in cands
    }
    result = backtrack_parents(selected, parent_of, context_char_budget=10**9)
    assert len(selected) <= k
    assert len(result.parents) <= k
    assert {p.parent_chunk_id for p in result.parents} == {
        parent_of[r.id].parent_chunk_id for r in selected
    }
    scores = [p.best_score for p in result.parents]
    assert scores == sorted(scores, reverse=True)
    assert [p.number for p in result.parents] == list(range(1, len(result.parents) + 1))
