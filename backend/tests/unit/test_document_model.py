"""Document 模型、doc_equivalent、切分数据类型与 hypothesis 策略的单元测试（任务 5.4）。"""

from __future__ import annotations

import dataclasses

import pytest
from hypothesis import given, settings

from app.content.chunk_types import ChildChunkPlan, ChunkPlan, ParentChunkPlan
from app.content.document import (
    CodeBlock,
    DocMeta,
    Document,
    Heading,
    ListBlock,
    ListItem,
    Paragraph,
    Table,
    doc_diff,
    doc_equivalent,
    is_valid_document,
    validate_document,
)
from tests.strategies.documents import documents, fix_adjacent_lists


def _doc(*blocks) -> Document:
    return Document(blocks=tuple(blocks))


# ---------------------------------------------------------------- 数据类


def test_dataclasses_are_frozen_and_hashable():
    d = _doc(Heading(1, "标题"), Paragraph("正文"))
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.blocks[0].level = 2  # type: ignore[misc]
    assert hash(d) == hash(_doc(Heading(1, "标题"), Paragraph("正文")))
    assert d.meta == DocMeta()


# ---------------------------------------------------------------- 合法性


def test_valid_document_example():
    d = _doc(
        Heading(2, "概述"),
        Paragraph("第一行\n第二行"),
        ListBlock(True, (ListItem("a", ListBlock(False, (ListItem("b"),))), ListItem("c"))),
        ListBlock(False, (ListItem("x"),)),
        Table(("h1", "h2"), (("a", ""), ("b", "c"))),
        CodeBlock("python", "def f():\n\n    return 1\n"),
        CodeBlock(None, "x"),
    )
    assert validate_document(d) == []


@pytest.mark.parametrize(
    "block",
    [
        Heading(0, "x"),
        Heading(7, "x"),
        Heading(1, "两\n行"),
        Heading(1, "   "),
        Heading(1, " 前导空白"),
        Paragraph(" \n "),
        Paragraph("段一\n\n段二"),
        ListBlock(True, ()),
        ListBlock(True, (ListItem(""),)),
        ListBlock(True, (ListItem("a", ListBlock(False, ())),)),
        Table((), ()),
        Table(("a", "b"), (("1",),)),
        Table(("a",), (("多\n行",),)),
        CodeBlock("", "x"),
        CodeBlock("py thon", "x"),
        CodeBlock("py", "a\rb"),
    ],
)
def test_invalid_blocks_are_rejected(block):
    assert not is_valid_document(_doc(block))


def test_adjacent_lists_with_same_ordering_are_invalid():
    a = ListBlock(True, (ListItem("a"),))
    b = ListBlock(False, (ListItem("b"),))
    assert not is_valid_document(_doc(a, a))
    assert is_valid_document(_doc(a, b, a))
    # 中间隔着其他块则不受限制
    assert is_valid_document(_doc(a, Paragraph("p"), a))


def test_fix_adjacent_lists_flips_to_alternate():
    a = ListBlock(True, (ListItem("a"),))
    fixed = fix_adjacent_lists([a, a, a])
    assert [b.ordered for b in fixed] == [True, False, True]


# ---------------------------------------------------------------- doc_equivalent


def test_equivalent_ignores_meta_and_paragraph_whitespace():
    a = Document((Paragraph("a  b\nc"),), DocMeta(title="x"))
    b = Document((Paragraph("a b c"),), DocMeta(title="y"))
    assert doc_equivalent(a, b)


@pytest.mark.parametrize(
    "a, b, fragment",
    [
        (_doc(Paragraph("a")), _doc(Paragraph("a"), Paragraph("b")), "数量"),
        (_doc(Paragraph("a")), _doc(Heading(1, "a")), "类型"),
        (_doc(Heading(1, "a")), _doc(Heading(2, "a")), "层级"),
        (_doc(Paragraph("a b")), _doc(Paragraph("ab")), "段落文本"),
        (
            _doc(ListBlock(True, (ListItem("a"),))),
            _doc(ListBlock(False, (ListItem("a"),))),
            "有序性",
        ),
        (
            _doc(ListBlock(True, (ListItem("a", ListBlock(True, (ListItem("b"),))),))),
            _doc(ListBlock(True, (ListItem("a"), ListItem("b")))),
            "列表项数量",
        ),
        (
            _doc(ListBlock(True, (ListItem("a", ListBlock(True, (ListItem("b"),))),))),
            _doc(ListBlock(True, (ListItem("a"),))),
            "嵌套",
        ),
        (_doc(Table(("a",), (("1",),))), _doc(Table(("a",), (("1",), ("2",)))), "行数"),
        (_doc(Table(("a",), (("1",),))), _doc(Table(("a", "b"), (("1", "2"),))), "列数"),
        (_doc(Table(("a",), (("1",),))), _doc(Table(("a",), (("2",),))), "单元格"),
        (_doc(CodeBlock("py", "x")), _doc(CodeBlock(None, "x")), "语言"),
        (_doc(CodeBlock("py", "x\n")), _doc(CodeBlock("py", "x")), "代码文本"),
        (_doc(CodeBlock("py", "  x")), _doc(CodeBlock("py", " x")), "代码文本"),
    ],
)
def test_non_equivalent_documents(a, b, fragment):
    d = doc_diff(a, b)
    assert d is not None and fragment in d
    assert not doc_equivalent(a, b) and not doc_equivalent(b, a)


# ---------------------------------------------------------------- 切分数据类型


def _plan() -> tuple[str, ChunkPlan]:
    md = "abcdefghij"
    c1 = ChildChunkPlan(seq=1, content="abcd", start=0, end=4)
    c2 = ChildChunkPlan(seq=2, content="cdefg", start=4, end=7, overlap_len=2)
    c3 = ChildChunkPlan(seq=1, content="hij", start=7, end=10, code_langs=("python",))
    p1 = ParentChunkPlan(seq=1, content="abcdefg", start=0, end=7, children=(c1, c2))
    p2 = ParentChunkPlan(seq=2, content="hij", start=7, end=10, children=(c3,))
    return md, ChunkPlan((p1, p2))


def test_chunk_plan_helpers_and_invariants():
    md, plan = _plan()
    assert plan.full_text() == md
    assert plan.child_count() == 3
    c2 = plan.parents[0].children[1]
    assert (c2.overlap_text, c2.own_text) == ("cd", "efg")
    assert plan.check_invariants(md, parent_max=10, child_max=5, overlap=2) == []


def test_chunk_plan_invariants_detect_violations():
    md, plan = _plan()
    errs = plan.check_invariants(md, parent_max=6, child_max=4, overlap=1)
    joined = "\n".join(errs)
    assert "parent_max" in joined and "child_max" in joined and "超过配置" in joined

    bad = dataclasses.replace(
        plan.parents[0],
        children=(plan.parents[0].children[0], dataclasses.replace(plan.parents[0].children[1], content="xxefg")),
    )
    errs = ChunkPlan((bad, plan.parents[1])).check_invariants(md, parent_max=10, child_max=5, overlap=2)
    assert any("重叠文本" in e for e in errs)

    skipped = dataclasses.replace(plan.parents[1], seq=3)
    errs = ChunkPlan((plan.parents[0], skipped)).check_invariants(md, parent_max=10, child_max=5, overlap=2)
    assert any("顺序号" in e for e in errs)


def test_child_chunk_rejects_bad_fields():
    with pytest.raises(ValueError):
        ChildChunkPlan(seq=0, content="a", start=0, end=1)
    with pytest.raises(ValueError):
        ChildChunkPlan(seq=1, content="a", start=0, end=1, overlap_len=2)
    with pytest.raises(ValueError):
        ParentChunkPlan(seq=0, content="a", start=0, end=1)


# ---------------------------------------------------------------- 策略


@settings(max_examples=200, deadline=None)
@given(documents())
def test_strategy_generates_valid_documents(doc):
    assert validate_document(doc) == []


@settings(max_examples=100, deadline=None)
@given(documents(stress_escapes=True, with_meta=False, min_blocks=1))
def test_stress_strategy_generates_valid_documents(doc):
    assert validate_document(doc) == []
    assert doc.meta == DocMeta()
    assert len(doc.blocks) >= 1
