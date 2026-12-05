"""父块回溯的单元测试（需求 7.11、10.2、11.1）。

数据库函数 ``fetch_parents_by_child_ids`` 依赖任务 3.1 的迁移，这里只测纯逻辑部分。
"""
from __future__ import annotations

from app.retrieval.backtrack import ParentRecord, backtrack_parents
from app.retrieval.types import RankedChild


def rec(pid: str, content: str = "x") -> ParentRecord:
    return ParentRecord(
        parent_chunk_id=pid,
        document_id=f"doc-{pid}",
        title=f"title-{pid}",
        site="site",
        url=f"https://example.com/{pid}",
        content=content,
    )


def child(i: int, score: float) -> RankedChild:
    return RankedChild(id=i, content="", score=score)


def test_dedup_best_score_and_numbering() -> None:
    parent_of = {1: rec("b"), 2: rec("a"), 3: rec("b"), 4: rec("c")}
    children = [child(1, 0.9), child(2, 0.8), child(3, 0.95), child(4, 0.1)]
    result = backtrack_parents(children, parent_of)
    assert [(p.parent_chunk_id, p.number, p.best_score) for p in result.parents] == [
        ("b", 1, 0.95),
        ("a", 2, 0.8),
        ("c", 3, 0.1),
    ]
    assert result.parents[0].hit_child_ids == (1, 3)
    assert result.parents[0].url == "https://example.com/b"
    assert len(result.parents) <= len(children)


def test_ties_broken_by_parent_id_ascending() -> None:
    parent_of = {1: rec("z"), 2: rec("m"), 3: rec("a")}
    result = backtrack_parents([child(1, 0.5), child(2, 0.5), child(3, 0.5)], parent_of)
    assert [p.parent_chunk_id for p in result.parents] == ["a", "m", "z"]
    assert [p.number for p in result.parents] == [1, 2, 3]


def test_empty_children_gives_empty_context() -> None:
    result = backtrack_parents([], {})
    assert result.parents == ()


def test_missing_parent_children_skipped() -> None:
    result = backtrack_parents([child(1, 0.9), child(2, 0.8)], {2: rec("a")})
    assert [p.parent_chunk_id for p in result.parents] == ["a"]
    assert result.parents[0].number == 1
    assert result.missing_child_ids == (1,)


def test_budget_drops_lowest_ranked_whole_blocks() -> None:
    parent_of = {1: rec("a", "x" * 10), 2: rec("b", "x" * 10), 3: rec("c", "x" * 10)}
    children = [child(1, 0.9), child(2, 0.8), child(3, 0.7)]
    result = backtrack_parents(children, parent_of, context_char_budget=20)
    assert [p.parent_chunk_id for p in result.parents] == ["a", "b"]
    assert [p.number for p in result.parents] == [1, 2]
    assert result.dropped_parent_ids == ("c",)
    assert all(len(p.content) == 10 for p in result.parents)  # 整块，不截断


def test_budget_does_not_skip_over_to_smaller_lower_ranked() -> None:
    parent_of = {1: rec("a", "x" * 10), 2: rec("b", "x" * 30), 3: rec("c", "x" * 1)}
    children = [child(1, 0.9), child(2, 0.8), child(3, 0.7)]
    result = backtrack_parents(children, parent_of, context_char_budget=20)
    assert [p.parent_chunk_id for p in result.parents] == ["a"]
    assert result.dropped_parent_ids == ("b", "c")


def test_first_parent_kept_even_if_over_budget() -> None:
    parent_of = {1: rec("a", "x" * 50), 2: rec("b", "x" * 5)}
    result = backtrack_parents([child(1, 0.9), child(2, 0.8)], parent_of, context_char_budget=10)
    assert [p.parent_chunk_id for p in result.parents] == ["a"]
    assert result.first_exceeds_budget is True
    assert result.dropped_parent_ids == ("b",)
