"""md_parser.parse_markdown 单元测试（任务 5.6，需求 6.1、6.7）。"""

from __future__ import annotations

from app.content.document import (
    CodeBlock,
    Heading,
    ListBlock,
    ListItem,
    Paragraph,
    Table,
    is_valid_document,
)
from app.content.md_parser import parse_markdown


def blocks(text: str):
    return parse_markdown(text).blocks


# ------------------------------------------------------------------ 标题与段落


def test_empty_input_gives_empty_document():
    assert blocks("") == ()
    assert blocks("\n\n  \n") == ()


def test_heading_levels_and_setext():
    md = "# H1\n\n## H2\n\n###### H6\n\nSetext\n======\n\nSub\n---\n"
    assert blocks(md) == (
        Heading(1, "H1"),
        Heading(2, "H2"),
        Heading(6, "H6"),
        Heading(1, "Setext"),
        Heading(2, "Sub"),
    )


def test_heading_closing_hashes_and_inline_flatten():
    assert blocks("## 标题 **粗** `code` ##") == (Heading(2, "标题 粗 code"),)


def test_empty_heading_is_dropped():
    assert blocks("#\n\ntext") == (Paragraph("text"),)


def test_paragraph_soft_break_kept_as_newline():
    assert blocks("第一行\n第二行\n   第三行") == (Paragraph("第一行\n第二行\n第三行"),)


def test_paragraph_hard_break_becomes_newline():
    assert blocks("a  \nb\\\nc") == (Paragraph("a\nb\nc"),)


def test_paragraphs_separated_by_blank_lines():
    assert blocks("a\n\n\n\nb") == (Paragraph("a"), Paragraph("b"))


def test_paragraph_keeps_inner_multiple_spaces():
    assert blocks("a  b   c") == (Paragraph("a  b   c"),)


# ------------------------------------------------------------------ 行内展平与转义


def test_inline_formatting_flattened():
    md = "*斜* **粗** ***both*** `行内代码` [链接文字](http://x.com/a?b=1) ![图片](http://x/y.png)"
    assert blocks(md) == (Paragraph("斜 粗 both 行内代码 链接文字 图片"),)


def test_link_target_dropped_and_autolink_text_kept():
    assert blocks("见 <https://example.com/p> 与 [a](u \"t\")") == (
        Paragraph("见 https://example.com/p 与 a"),
    )


def test_inline_code_content_kept_verbatim():
    assert blocks("用 ``a ` b`` 表示") == (Paragraph("用 a ` b 表示"),)


def test_backslash_escapes_restored():
    md = r"\\ \* \_ \` \# \[ \] \< \> \| \~ 1\. \- \+"
    assert blocks(md) == (Paragraph("\\ * _ ` # [ ] < > | ~ 1. - +"),)


def test_escaped_line_starts_stay_paragraph_text():
    md = "\\# 不是标题\n\\> 不是引用\n\\- 不是列表\n1\\. 不是有序\n\\``` 不是围栏"
    assert blocks(md) == (Paragraph("# 不是标题\n> 不是引用\n- 不是列表\n1. 不是有序\n``` 不是围栏"),)


def test_non_escapable_backslash_kept_and_entities_decoded():
    assert blocks(r"a\b &amp; &lt;") == (Paragraph("a\\b & <"),)


def test_raw_html_kept_as_literal_text():
    assert blocks("<div>hi</div>") == (Paragraph("<div>hi</div>"),)


# ------------------------------------------------------------------ 列表


def test_unordered_and_ordered_lists():
    md = "- a\n- b\n\n1. x\n2. y\n"
    assert blocks(md) == (
        ListBlock(False, (ListItem("a"), ListItem("b"))),
        ListBlock(True, (ListItem("x"), ListItem("y"))),
    )


def test_ordered_list_start_number_not_kept():
    assert blocks("5. a\n6. b") == (ListBlock(True, (ListItem("a"), ListItem("b"))),)


def test_nested_lists_mixed_types():
    md = (
        "- a\n"
        "  1. a1\n"
        "     - a1x\n"
        "  2. a2\n"
        "- b\n"
        "  - b1\n"
    )
    assert blocks(md) == (
        ListBlock(
            False,
            (
                ListItem(
                    "a",
                    ListBlock(
                        True,
                        (
                            ListItem("a1", ListBlock(False, (ListItem("a1x"),))),
                            ListItem("a2"),
                        ),
                    ),
                ),
                ListItem("b", ListBlock(False, (ListItem("b1"),))),
            ),
        ),
    )


def test_loose_list_and_inline_in_items():
    md = "- **粗** [链](u)\n\n- `c`\n"
    assert blocks(md) == (ListBlock(False, (ListItem("粗 链"), ListItem("c"))),)


def test_list_item_with_code_block_is_hoisted_after_list():
    md = "- a\n\n  ```py\n  x = 1\n  ```\n- b\n"
    assert blocks(md) == (
        ListBlock(False, (ListItem("a"), ListItem("b"))),
        CodeBlock("py", "x = 1"),
    )


def test_list_item_multiple_paragraphs_joined():
    assert blocks("- a\n\n  b\n") == (ListBlock(False, (ListItem("a b"),)),)


def test_sibling_sublists_merged_into_one_children():
    md = "- a\n  - x\n  1. y\n"
    (lb,) = blocks(md)
    assert lb.items[0].children == ListBlock(False, (ListItem("x"), ListItem("y")))


# ------------------------------------------------------------------ 表格


def test_table_basic():
    md = "| 名称 | 值 |\n| --- | --- |\n| a | 1 |\n| b | 2 |\n"
    assert blocks(md) == (Table(("名称", "值"), (("a", "1"), ("b", "2"))),)


def test_table_header_only():
    assert blocks("| a | b |\n|---|---|\n") == (Table(("a", "b"), ()),)


def test_table_empty_cells_and_no_outer_pipes():
    md = "a | b | c\n--|--|--\n|  | x |  |\n| | | z\n"
    assert blocks(md) == (Table(("a", "b", "c"), (("", "x", ""), ("", "", "z"))),)


def test_table_escaped_pipe_restored():
    md = "| a\\|b | c |\n|---|---|\n| x\\|y | `p\\|q` |\n"
    assert blocks(md) == (Table(("a|b", "c"), (("x|y", "p|q"),)),)


def test_table_inline_formatting_flattened():
    md = "| **h** | [l](u) |\n|---|---|\n| `c` | *e* |\n"
    assert blocks(md) == (Table(("h", "l"), (("c", "e"),)),)


def test_table_short_and_long_rows_normalized_to_header_width():
    md = "| a | b |\n|---|---|\n| 1 |\n| 1 | 2 | 3 |\n"
    (t,) = blocks(md)
    assert t.rows == (("1", ""), ("1", "2"))


def test_table_between_paragraphs():
    md = "前\n\n| a |\n|---|\n| 1 |\n\n后\n"
    assert blocks(md) == (Paragraph("前"), Table(("a",), (("1",),)), Paragraph("后"))


# ------------------------------------------------------------------ 代码块


def test_fenced_code_with_language_and_trailing_newline_removed():
    assert blocks("```python\nprint(1)\n```\n") == (CodeBlock("python", "print(1)"),)


def test_fenced_code_without_info_gives_none():
    assert blocks("```\nx\n```") == (CodeBlock(None, "x"),)
    assert blocks("```   \nx\n```") == (CodeBlock(None, "x"),)


def test_fence_lang_is_first_word_of_info():
    assert blocks("```js title=a.js\nx\n```") == (CodeBlock("js", "x"),)


def test_code_keeps_indent_tabs_and_blank_lines():
    code = "def f():\n\n    return 1\n\t\n  x"
    assert blocks(f"```py\n{code}\n```") == (CodeBlock("py", code),)


def test_only_one_trailing_newline_stripped():
    # 代码 "x\n" 由 Printer 输出为 "```\nx\n\n```"
    assert blocks("```\nx\n\n```") == (CodeBlock(None, "x\n"),)
    assert blocks("```\nx\n\n\n```") == (CodeBlock(None, "x\n\n"),)


def test_empty_fenced_code():
    assert blocks("```\n```") == (CodeBlock(None, ""),)


def test_code_with_backticks_in_long_fence():
    code = "a\n```\nb\n``\n`"
    assert blocks(f"````\n{code}\n````") == (CodeBlock(None, code),)
    assert blocks("`````rust\n````\n`````") == (CodeBlock("rust", "````"),)


def test_tilde_fence():
    assert blocks("~~~sh\necho ```\n~~~") == (CodeBlock("sh", "echo ```"),)
    assert blocks("~~~~\n~~~\nx\n~~~~") == (CodeBlock(None, "~~~\nx"),)


def test_code_line_with_leading_spaces_that_look_like_fence():
    code = "   ```\nx"
    assert blocks(f"````\n{code}\n````") == (CodeBlock(None, code),)


def test_indented_code_block():
    assert blocks("段落\n\n    a\n    b\n") == (Paragraph("段落"), CodeBlock(None, "a\nb"))


def test_unclosed_fence_runs_to_end():
    assert blocks("```go\nx") == (CodeBlock("go", "x"),)


def test_code_not_touched_by_inline_rules():
    code = "*a* [b](c) \\n &amp; | `"
    assert blocks(f"```\n{code}\n```") == (CodeBlock(None, code),)


# ------------------------------------------------------------------ 其他结构


def test_blockquote_flattened_and_hr_dropped():
    md = "> 引用\n>\n> - 项\n\n---\n\n后"
    assert blocks(md) == (Paragraph("引用"), ListBlock(False, (ListItem("项"),)), Paragraph("后"))


def test_mixed_document_order_and_validity():
    md = (
        "# 标题\n\n段落一\n续行\n\n- a\n- b\n\n1. x\n\n"
        "| h |\n|---|\n| c |\n\n```sh\nls\n```\n"
    )
    doc = parse_markdown(md)
    assert [type(b).__name__ for b in doc.blocks] == [
        "Heading",
        "Paragraph",
        "ListBlock",
        "ListBlock",
        "Table",
        "CodeBlock",
    ]
    assert is_valid_document(doc)
