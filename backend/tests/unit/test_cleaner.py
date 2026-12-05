"""Content_Cleaner 单元测试（需求 22.4 – 22.9、22.15）。"""

from __future__ import annotations

import hashlib

import pytest

from app.content.cleaner import (
    CleaningError,
    clean_document,
    clean_for_ingest,
    clean_text,
    content_hash,
    ensure_min_body,
)
from app.content.document import (
    CodeBlock,
    DocMeta,
    Document,
    Heading,
    ListBlock,
    ListItem,
    Paragraph,
    Table,
    doc_equivalent,
    validate_document,
)
from app.content.parser import ParseError, ParseErrorCategory
from app.settings.schema import CleaningSettings


def doc(*blocks) -> Document:
    return Document(tuple(blocks))


def clean(*blocks, cfg=None) -> Document:
    out = clean_document(doc(*blocks), cfg)
    assert validate_document(out) == []
    assert doc_equivalent(clean_document(out, cfg), out)  # 幂等
    return out


# ---------------------------------------------------------------- 实体与标签


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("a <b>bold</b> text", "a bold text"),
        ("x<br/>y", "xy"),
        ("&lt;div&gt;hello&lt;/div&gt;", "hello"),  # 实体解码后产生标签，再删除
        ("&amp;lt;b&amp;gt;t&amp;lt;/b&amp;gt;", "t"),  # 多层嵌套实体
        ("a<!-- 注释 \n 多行 -->b", "ab"),
        ("<p class=\"x\" data-a='>'>ok", "'>ok"),  # 属性值内的 > 按正则结束标签，余下作为普通文本
        ("a < b and c > d", "a < b and c > d"),  # 不是标签形式
        ("1<2>3", "1<2>3"),
        ("&copy; 2024 &#x4e2d;&#25991;", "© 2024 中文"),
        ("<<b>div>x", "x"),  # 删除标签后拼出新标签
    ],
)
def test_entities_and_tags(raw, expected):
    assert clean_text(raw) == expected


def test_tags_removed_in_every_element_but_code():
    code = CodeBlock("html", "<div>&lt;x&gt;</div>")
    out = clean(Heading(2, "<b>标题</b>"), Paragraph("<i>段</i>落"), ListBlock(False, (ListItem("<u>项</u>"),)),
                Table(("<b>h</b>",), (("&lt;i&gt;c",),)), code)
    assert out.blocks[0] == Heading(2, "标题")
    assert out.blocks[1] == Paragraph("段落")
    assert out.blocks[2] == ListBlock(False, (ListItem("项"),))
    assert out.blocks[3] == Table(("h",), (("c",),))
    assert out.blocks[4] is code


# ---------------------------------------------------------------- 空白与字符


def test_zero_width_soft_hyphen_and_controls_removed():
    assert clean_text("a\u200bb\u200cc\u200dd\ufeffe\u00adf") == "abcdef"
    assert clean_text("a\x00b\x07c\x7fd\x85e\rf") == "abcdef"


def test_nbsp_ideographic_space_become_space_and_whitespace_collapses():
    assert clean_text("  a\u00a0\u00a0b\u3000c \n\t d\t\n ") == "a b c d"


def test_zero_width_split_entity_and_tag_are_restored_then_removed():
    assert clean_text("&l\u200bt;b&g\u200bt;x") == "x"
    assert clean_text("<\u200bb>y") == "y"


def test_paragraph_newlines_merge_into_single_space():
    out = clean(Paragraph("第一行\n第二行\n\n第三行"))
    assert out.blocks == (Paragraph("第一行 第二行 第三行"),)


# ---------------------------------------------------------------- 空元素与噪声


def test_empty_elements_removed_but_table_cells_kept():
    t = Table(("a", "<b></b>"), (("\u200b", "x"), ("y", " ")))
    out = clean(Heading(1, "&nbsp;"), Paragraph("<br>"), ListBlock(True, (ListItem("\u200b"),)), t)
    assert out.blocks == (Table(("a", ""), (("", "x"), ("y", ""))),)


def test_empty_list_item_children_spliced_and_empty_nested_list_dropped():
    lb = ListBlock(
        False,
        (
            ListItem("<i></i>", ListBlock(True, (ListItem("子1"), ListItem("子2")))),
            ListItem("保留", ListBlock(False, (ListItem("\u200b"),))),
        ),
    )
    out = clean(lb)
    assert out.blocks == (ListBlock(False, (ListItem("子1"), ListItem("子2"), ListItem("保留"))),)


def test_default_noise_phrases_removed_case_insensitively():
    blocks = [
        Paragraph("复制代码"),
        Paragraph("  Edit THIS page "),
        Heading(2, "返回顶部"),
        ListBlock(False, (ListItem("上一页"), ListItem("下一页"), ListItem("在 GitHub 上编辑此页"), ListItem("编辑此页"))),
        Paragraph("复制 全文"),  # 非完全相同：保留
        Paragraph("复制"),
    ]
    out = clean(*blocks)
    assert out.blocks == (Paragraph("复制 全文"),)


def test_noise_after_tag_removal_and_custom_phrases():
    cfg = CleaningSettings(noise_phrases=("  Share This  ", ""))
    out = clean(Paragraph("<b>share</b> this"), Paragraph("复制代码"), cfg=cfg)
    assert out.blocks == (Paragraph("复制代码"),)


def test_noise_not_applied_to_table_cells_or_code():
    t = Table(("复制", "上一页"), (("返回顶部", "x"),))
    code = CodeBlock(None, "复制")
    out = clean(t, code)
    assert out.blocks == (t, code)


def test_noise_list_item_with_children_keeps_children():
    lb = ListBlock(False, (ListItem("复制", ListBlock(False, (ListItem("正文"),))),))
    assert clean(lb).blocks == (ListBlock(False, (ListItem("正文"),)),)


# ---------------------------------------------------------------- 代码块与列表合并


def test_code_block_untouched_char_for_char():
    code = CodeBlock("py", "  x = '<b>&amp;</b>'\u200b\t\n\n\u00a0y  \x07\n")
    out = clean(code)
    assert out.blocks[0] == code
    assert out.blocks[0].code == code.code and out.blocks[0].lang == "py"


def test_adjacent_same_ordering_lists_merged_after_deleting_middle():
    a = ListBlock(False, (ListItem("a"),))
    b = ListBlock(False, (ListItem("b", ListBlock(True, (ListItem("b1"),))),))
    out = clean(a, Paragraph("复制"), b)
    assert out.blocks == (ListBlock(False, (ListItem("a"), ListItem("b", ListBlock(True, (ListItem("b1"),))))),)


def test_adjacent_lists_with_different_ordering_not_merged():
    a = ListBlock(False, (ListItem("a"),))
    b = ListBlock(True, (ListItem("b"),))
    assert clean(a, Paragraph("下一页"), b).blocks == (a, b)


def test_list_emptied_by_cleaning_is_dropped_and_neighbours_merge():
    a = ListBlock(True, (ListItem("a"),))
    dead = ListBlock(False, (ListItem("\u200b"),))
    b = ListBlock(True, (ListItem("b"),))
    assert clean(a, dead, b).blocks == (ListBlock(True, (ListItem("a"), ListItem("b"))),)


def test_meta_preserved_and_heading_level_kept():
    meta = DocMeta(title="t", source_url="https://e.com/1")
    out = clean_document(Document((Heading(3, "<b>x</b>"),), meta))
    assert out.meta == meta and out.blocks == (Heading(3, "x"),)


def test_idempotent_on_messy_document():
    d = doc(
        Heading(1, "&lt;h&gt; T\u200b"),
        Paragraph("a &amp;lt;i&amp;gt; b\n c"),
        ListBlock(False, (ListItem("x"),)),
        Paragraph("复制"),
        ListBlock(False, (ListItem("y"),)),
        Table(("h",), (("&nbsp;",),)),
    )
    once = clean_document(d)
    assert validate_document(once) == []
    assert doc_equivalent(clean_document(once), once)


# ---------------------------------------------------------------- 正文长度与哈希


def _body(n: int) -> Document:
    return doc(Paragraph("字" * n))


def test_min_body_boundary_200_chars():
    ensure_min_body(_body(200))
    with pytest.raises(ParseError) as ei:
        ensure_min_body(_body(199), "https://e.com/x")
    assert ei.value.category is ParseErrorCategory.TOO_SHORT
    assert ei.value.url == "https://e.com/x"


def test_body_length_measured_after_cleaning_and_ignoring_whitespace():
    padded = doc(Paragraph("字 " * 100 + "<b></b>"), Paragraph("复制"), Paragraph("<i>" + "x" * 100 + "</i>"))
    assert clean_for_ingest(padded)  # 100 + 100 = 200
    short = doc(Paragraph("字" * 199 + "\u200b"), Paragraph("复制代码"))
    with pytest.raises(ParseError) as ei:
        clean_for_ingest(short)
    assert ei.value.category is ParseErrorCategory.TOO_SHORT


def test_code_counts_toward_body_length():
    assert clean_for_ingest(doc(CodeBlock(None, "x" * 200)))


def test_content_hash_stable_and_sha256():
    md = "# 标题\n\n正文 <b>"
    h = content_hash(md)
    assert h == content_hash(md) == hashlib.sha256(md.encode("utf-8")).hexdigest()
    assert len(h) == 64 and h == h.lower() and set(h) <= set("0123456789abcdef")
    assert content_hash(md + " ") != h


# ---------------------------------------------------------------- 错误


def test_unexpected_error_wrapped_as_cleaning_error():
    bad = Document((object(),), DocMeta(source_url="https://e.com/bad"))  # type: ignore[arg-type]
    with pytest.raises(CleaningError) as ei:
        clean_document(bad)
    assert ei.value.url == "https://e.com/bad"
