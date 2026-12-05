"""Document_Printer 具体格式用例（需求 6.5、6.6；设计 5.2）。"""

from __future__ import annotations

import pytest

from app.content.document import (
    CodeBlock,
    Document,
    Heading,
    ListBlock,
    ListItem,
    Paragraph,
    Table,
    validate_document,
)
from app.content.printer import print_markdown


def _doc(*blocks) -> Document:
    return Document(blocks=tuple(blocks))


def _items(*texts: str) -> tuple[ListItem, ...]:
    return tuple(ListItem(t) for t in texts)


def test_empty_document_prints_empty_string() -> None:
    assert print_markdown(_doc()) == ""


@pytest.mark.parametrize("level", range(1, 7))
def test_heading_prefix_count_equals_level(level: int) -> None:
    assert print_markdown(_doc(Heading(level, "标题"))) == "#" * level + " 标题"


def test_blocks_separated_by_single_blank_line() -> None:
    out = print_markdown(_doc(Heading(1, "A"), Paragraph("正文"), Heading(2, "B")))
    assert out == "# A\n\n正文\n\n## B"


def test_plain_paragraph_unchanged_and_soft_break_kept() -> None:
    assert print_markdown(_doc(Paragraph("hello world\n第二行"))) == "hello world\n第二行"


def test_paragraph_escapes_inline_specials() -> None:
    out = print_markdown(_doc(Paragraph(r"a*b_c`d [e] <f> g|h #i ~j \k")))
    assert out == r"a\*b\_c\`d \[e\] \<f\> g\|h \#i \~j \\k"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("# 标题", r"\# 标题"),
        ("> 引用", r"\> 引用"),
        ("- 项", r"\- 项"),
        ("+ 项", r"\+ 项"),
        ("* 项", r"\* 项"),
        ("1. 项", r"1\. 项"),
        ("2) 项", r"2\) 项"),
        ("---", r"\---"),
        ("***", r"\*\*\*"),
        ("```", r"\`\`\`"),
        ("===", r"\==="),
        ("正文\n- 项\n3. 项", "正文\n\\- 项\n3\\. 项"),
    ],
)
def test_paragraph_escapes_line_start_markers(text: str, expected: str) -> None:
    assert print_markdown(_doc(Paragraph(text))) == expected


def test_paragraph_ampersand_only_escaped_when_entity_like() -> None:
    assert print_markdown(_doc(Paragraph("R&D 与 a & b"))) == "R&D 与 a & b"
    # 实体形式的 & 被转义；其中的 # 也按行内特殊字符转义
    assert print_markdown(_doc(Paragraph("&amp; &#35; &#x23;"))) == r"\&amp; \&\#35; \&\#x23;"


def test_unordered_and_ordered_lists() -> None:
    out = print_markdown(
        _doc(
            ListBlock(False, _items("甲", "乙")),
            ListBlock(True, _items("一", "二", "三")),
        )
    )
    assert out == "- 甲\n- 乙\n\n1. 一\n2. 二\n3. 三"


def test_nested_list_indentation() -> None:
    inner_o = ListBlock(True, _items("x", "y"))
    inner_u = ListBlock(False, _items("p"))
    lb = ListBlock(
        False,
        (
            ListItem("a", inner_o),
            ListItem("b", ListBlock(True, (ListItem("c", inner_u),))),
        ),
    )
    assert print_markdown(_doc(lb)) == (
        "- a\n"
        "  1. x\n"
        "  2. y\n"
        "- b\n"
        "  1. c\n"
        "     - p"
    )


def test_ordered_parent_nests_with_three_spaces() -> None:
    lb = ListBlock(True, (ListItem("a", ListBlock(False, _items("b"))), ListItem("c")))
    assert print_markdown(_doc(lb)) == "1. a\n   - b\n2. c"


def test_list_item_line_start_marker_escaped() -> None:
    out = print_markdown(_doc(ListBlock(False, _items("- 子项", "1. 假编号", "#标签"))))
    assert out == "- \\- 子项\n- 1\\. 假编号\n- \\#标签"


def test_table_keeps_header_separator_and_rows() -> None:
    t = Table(header=("名称", "值"), rows=(("a", "1"), ("b", "")))
    assert print_markdown(_doc(t)) == "| 名称 | 值 |\n| --- | --- |\n| a | 1 |\n| b |  |"


def test_table_without_rows_keeps_header() -> None:
    assert print_markdown(_doc(Table(header=("A",), rows=()))) == "| A |\n| --- |"


def test_table_cell_pipe_escaped() -> None:
    t = Table(header=("a|b", "c"), rows=(("x|y", "z"),))
    assert print_markdown(_doc(t)) == "| a\\|b | c |\n| --- | --- |\n| x\\|y | z |"


def test_table_cell_newline_replaced_by_space() -> None:
    t = Table(header=("h",), rows=(("a\nb",),))
    assert print_markdown(_doc(t)) == "| h |\n| --- |\n| a b |"


def test_code_block_with_language() -> None:
    out = print_markdown(_doc(CodeBlock("python", "def f():\n\n    return 1\n")))
    assert out == "```python\ndef f():\n\n    return 1\n\n```"


def test_code_block_without_language() -> None:
    assert print_markdown(_doc(CodeBlock(None, "x = 1"))) == "```\nx = 1\n```"


@pytest.mark.parametrize(
    ("code", "fence"),
    [
        ("a ` b", "```"),
        ("``", "```"),
        ("```", "````"),
        ("x\n````\ny", "`````"),
        ("a ``` b ` c", "````"),
    ],
)
def test_code_fence_longer_than_longest_backtick_run(code: str, fence: str) -> None:
    assert print_markdown(_doc(CodeBlock("js", code))) == f"{fence}js\n{code}\n{fence}"


def test_code_content_preserved_verbatim() -> None:
    code = "\tindent\n  \n    # not heading\n| not | table |\n- not list"
    out = print_markdown(_doc(CodeBlock(None, code)))
    assert out == f"```\n{code}\n```"


def test_printing_is_deterministic_and_does_not_mutate() -> None:
    doc = _doc(
        Heading(2, "T"),
        Paragraph("a *b* 1. c"),
        ListBlock(True, (ListItem("x", ListBlock(False, _items("y"))),)),
        Table(("h",), (("c",),)),
        CodeBlock("sh", "echo ```"),
    )
    assert validate_document(doc) == []
    first = print_markdown(doc)
    assert print_markdown(doc) == first
    assert print_markdown(doc) == first


def test_unknown_block_and_bad_level_raise() -> None:
    with pytest.raises(ValueError):
        print_markdown(_doc(Heading(7, "x")))
    with pytest.raises(ValueError):
        print_markdown(Document(blocks=("oops",)))  # type: ignore[arg-type]
