"""引用抽取单元测试（需求 11.1、11.2、11.5）。"""

from __future__ import annotations

import pytest

from app.agents.citations import Citation, extract_citations
from app.retrieval.types import ContextParent


def _parents(m: int, *, doc_of=lambda i: f"doc{i}", title_of=lambda i: f"T{i}") -> list[ContextParent]:
    return [
        ContextParent(
            parent_chunk_id=f"p{i}",
            document_id=doc_of(i),
            title=title_of(i),
            site=f"site{i}",
            url=f"https://example.com/{i}",
            content=f"content{i}",
            number=i,
            best_score=1.0,
        )
        for i in range(1, m + 1)
    ]


def _ns(answer: str, m: int) -> list[int]:
    return [c.n for c in extract_citations(answer, _parents(m))]


def test_basic_dedup_and_ascending_order() -> None:
    assert _ns("先看 [3]，再看[1][3]，最后 [2]。", 3) == [1, 2, 3]


def test_fields_match_parent() -> None:
    (c,) = extract_citations("见 [2]", _parents(2))
    assert c == Citation(
        n=2,
        parent_chunk_id="p2",
        title="T2",
        site="site2",
        url="https://example.com/2",
        content="content2",
    )
    assert c.to_dict()["parent_chunk_id"] == "p2"


def test_same_document_different_parents_are_separate_items() -> None:
    parents = _parents(2, doc_of=lambda i: "same-doc")
    result = extract_citations("[1][2]", parents)
    assert [c.parent_chunk_id for c in result] == ["p1", "p2"]


@pytest.mark.parametrize("title", [None, "", "   "])
def test_empty_title_falls_back_to_url(title: str | None) -> None:
    (c,) = extract_citations("[1]", _parents(1, title_of=lambda i: title))
    assert c.title == "https://example.com/1"


def test_m_zero_is_always_empty() -> None:
    assert extract_citations("[1][2][0]", []) == []


@pytest.mark.parametrize(
    "answer",
    ["[0]", "[4]", "[-1]", "[a]", "[1,2]", "[1-3]", "[ 1 ]", "[01]", "[１]", "[" + "9" * 5000 + "]", "[]"],
)
def test_invalid_markers_are_ignored(answer: str) -> None:
    assert _ns(answer, 3) == []


def test_partial_answer_does_not_raise() -> None:
    assert _ns("依据资料 [1] 与 [", 3) == [1]
    assert _ns("依据资料 [1] 与 [2", 3) == [1]
    assert _ns("[", 3) == []
    assert _ns("", 3) == []


def test_markdown_link_text_is_not_a_marker() -> None:
    assert _ns("参见 [官方文档](https://example.com) 与 [2]", 3) == [2]


def test_code_regions_are_not_excluded() -> None:
    # 设计 Property 21 对任意文本逐字扫描，不为代码区域设例外。
    assert _ns("行内 `a[1]` 与\n```py\nx = y[2]\n```\n", 3) == [1, 2]
