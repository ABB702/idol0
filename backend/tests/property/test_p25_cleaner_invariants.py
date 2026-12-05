"""属性 25：文本清洗不变式。

对任意结构化 Document（文本中随机混入零宽字符、软连字符、控制字符、不间断空格、全角空格、
嵌套实体如 ``&amp;lt;``、HTML 标签与注释、孤立的 ``<`` ``>``、噪声短语及其大小写变体），
``clean_document`` 之后，代码块以外的文本：

* 不含零宽字符、软连字符与除换行制表以外的控制字符；不含连续空白，首尾无空白；
* 不含符合标签形式的标签或注释，且再次执行实体解码与标签删除不改变文本；
* 不符合标签形式的 ``<`` ``>`` 被保留；
* 不含与噪声短语（不区分大小写）全文相同的段落、列表项或标题；
* 表格行列结构不变；
* 不含空文本的标题、段落、列表项。

**Validates: Requirements 22.4, 22.5, 22.6, 22.8**
"""

from __future__ import annotations

import html
import re
from typing import Iterator

from hypothesis import given, settings
from hypothesis import strategies as st

from app.content.cleaner import clean_document
from app.content.document import (
    Block,
    CodeBlock,
    Document,
    Heading,
    ListBlock,
    ListItem,
    Paragraph,
    Table,
)
from app.settings.schema import DEFAULT_NOISE_PHRASES, CleaningSettings

_SETTINGS = settings(max_examples=200, deadline=None)

# 设计 5.3 规定的标签 / 注释形式
_TAG_RE = re.compile(r"<!--.*?-->|</?[A-Za-z][^<>]*>", re.DOTALL)

_CUSTOM_CFG = CleaningSettings(noise_phrases=("  Sponsored Content  ", "ADVERTISEMENT", "点击 展开"))
_CFGS = [CleaningSettings(), _CUSTOM_CFG]

# ------------------------------------------------------------------ 生成器

_DROP_CHARS = ["\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad", "\x00", "\x01", "\x07", "\x08", "\x0b", "\x0c", "\x1b", "\x7f", "\x85", "\x9f"]
_WS_SEPS = [" ", "  ", "\t", "\n", "\r\n", "\u00a0", "\u3000", "\u2003", " \u00a0 ", "\n\n"]

_letter = st.one_of(
    st.characters(whitelist_categories=("Lu", "Ll"), max_codepoint=0x7F),
    st.characters(min_codepoint=0x4E00, max_codepoint=0x9FFF),
)
_body_char = st.one_of(_letter, _letter, st.sampled_from(list("0123456789,.;?!()/+-=:@%^'\"，。！？")))
_word = st.builds(lambda f, r: f + "".join(r), _letter, st.lists(_body_char, max_size=6))


@st.composite
def _dirty_word(draw: st.DrawFn) -> str:
    """普通词，字符之间随机夹杂零宽 / 软连字符 / 控制字符。"""
    w = draw(_word)
    out: list[str] = []
    for ch in w:
        out.append(ch)
        if draw(st.integers(0, 5)) == 0:
            out.append(draw(st.sampled_from(_DROP_CHARS)))
    return "".join(out)


_tagged = st.builds(
    lambda w, t: t.format(w=w),
    _word,
    st.sampled_from(
        [
            "<b>{w}</b>",
            '<a href="https://x.test/?a=1&amp;b=2">{w}</a>',
            "<span class='c'>{w}",
            "{w}</p>",
            "<!-- {w} -->{w}",
            "<br/>{w}",
            "<!--\n{w}\n-->",
            "<DIV\n id=1>{w}</DIV>",
        ]
    ),
)
# 嵌套 / 多层实体：解码后才出现标签、零宽字符、不间断空格等
_entity = st.builds(
    lambda w, t: t.format(w=w),
    _word,
    st.sampled_from(
        [
            "&amp;lt;b&amp;gt;{w}&amp;lt;/b&amp;gt;",
            "&lt;i&gt;{w}&lt;/i&gt;",
            "&amp;amp;lt;p&amp;amp;gt;{w}",
            "&amp;lt;!-- {w} --&amp;gt;",
            "{w}&#8203;{w}",
            "{w}&shy;{w}",
            "{w}&nbsp;{w}",
            "{w}&#x3000;{w}",
            "{w}&#9;{w}",
            "&amp;#8203;{w}",
        ]
    ),
)
_isolated = st.sampled_from(["<", ">", "&lt;", "&gt;", "&amp;lt;", "&amp;gt;"])

_piece = st.one_of(_word, _word, _dirty_word(), _tagged, _entity, _isolated)
_sep = st.sampled_from(_WS_SEPS + ["\u200b", "", "&nbsp;", "&#8203;", " \x00 "])


def _join(pieces: list[str], seps: list[str]) -> str:
    out = [pieces[0]]
    for p, s in zip(pieces[1:], seps):
        out.append(s)
        out.append(p)
    return "".join(out)


@st.composite
def _dirty_text_plain(draw: st.DrawFn) -> str:
    pieces = draw(st.lists(_piece, min_size=1, max_size=6))
    seps = draw(st.lists(_sep, min_size=len(pieces), max_size=len(pieces)))
    lead = draw(st.sampled_from(["", " ", "\n", "\u00a0\u3000", "\u200b", "<p>"]))
    trail = draw(st.sampled_from(["", " ", "\t\n", "\u3000", "\ufeff", "</p>"]))
    return lead + _join(pieces, seps) + trail


def _noise_variant(phrase: str) -> st.SearchStrategy[str]:
    """噪声短语的大小写变体，内部空白与外围带随机脏数据（全文仍等于噪声短语）。"""

    @st.composite
    def build(draw: st.DrawFn) -> str:
        core = phrase.strip()
        chars: list[str] = []
        for ch in core:
            if ch == " ":
                chars.append(draw(st.sampled_from(_WS_SEPS)))
            else:
                chars.append(draw(st.sampled_from([ch.lower(), ch.upper()])))
                if draw(st.integers(0, 6)) == 0:
                    chars.append(draw(st.sampled_from(["\u200b", "\u00ad", "\x00"])))
        body = "".join(chars)
        wrap = draw(st.sampled_from(["{}", "<b>{}</b>", "<!-- n -->{}", "{}<br/>", "&lt;i&gt;{}&lt;/i&gt;"]))
        pad_l = draw(st.sampled_from(["", " ", "\n", "\u00a0", "\u3000", "\u200b"]))
        pad_r = draw(st.sampled_from(["", " ", "\t", "\u00a0", "\ufeff"]))
        return pad_l + wrap.format(body) + pad_r

    return build()


def _text_for(cfg: CleaningSettings) -> st.SearchStrategy[str]:
    phrases = [p for p in cfg.noise_phrases if p.strip()]
    noise = st.one_of(*[_noise_variant(p) for p in phrases])
    empty_like = st.sampled_from(["", " ", "\n\t", "\u200b", "<br/>", "<!-- x -->", "&nbsp;", "\u3000\u00a0"])
    return st.one_of(_dirty_text_plain(), _dirty_text_plain(), noise, empty_like)


def _list_block(text: st.SearchStrategy[str]) -> st.SearchStrategy[ListBlock]:
    def extend(children: st.SearchStrategy[ListBlock]) -> st.SearchStrategy[ListBlock]:
        item = st.builds(ListItem, text=text, children=st.one_of(st.none(), children))
        return st.builds(ListBlock, ordered=st.booleans(), items=st.lists(item, min_size=1, max_size=3).map(tuple))

    leaf = st.builds(
        ListBlock,
        ordered=st.booleans(),
        items=st.lists(st.builds(ListItem, text=text), min_size=1, max_size=3).map(tuple),
    )
    return st.recursive(leaf, extend, max_leaves=6)


def _table(text: st.SearchStrategy[str]) -> st.SearchStrategy[Table]:
    def build(ncols: int) -> st.SearchStrategy[Table]:
        row = st.lists(text, min_size=ncols, max_size=ncols).map(tuple)
        return st.builds(
            Table,
            header=st.lists(text, min_size=ncols, max_size=ncols).map(tuple),
            rows=st.lists(row, max_size=3).map(tuple),
        )

    return st.integers(1, 4).flatmap(build)


def _code_block() -> st.SearchStrategy[CodeBlock]:
    code = st.text(alphabet=st.sampled_from(list("ab <>&;\n\t\u200b\u00a0\x01")) , max_size=20)
    return st.builds(CodeBlock, lang=st.one_of(st.none(), st.just("python")), code=code)


def _blocks(cfg: CleaningSettings) -> st.SearchStrategy[Block]:
    text = _text_for(cfg)
    return st.one_of(
        st.builds(Heading, level=st.integers(1, 6), text=text),
        st.builds(Paragraph, text=text),
        _list_block(text),
        _table(text),
        _code_block(),
    )


@st.composite
def dirty_documents(draw: st.DrawFn) -> tuple[Document, CleaningSettings]:
    """含脏文本的 Document（不要求满足 validate_document）与清洗配置。"""
    cfg = draw(st.sampled_from(_CFGS))
    bs = draw(st.lists(_blocks(cfg), max_size=8))
    return Document(tuple(bs)), cfg


# ------------------------------------------------------------------ 辅助


def _list_texts(lb: ListBlock) -> Iterator[str]:
    for item in lb.items:
        yield item.text
        if item.children is not None:
            yield from _list_texts(item.children)


def _flow_texts(doc: Document) -> list[str]:
    """标题 / 段落 / 列表项文本（适用噪声短语规则的元素）。"""
    out: list[str] = []
    for b in doc.blocks:
        if isinstance(b, (Heading, Paragraph)):
            out.append(b.text)
        elif isinstance(b, ListBlock):
            out.extend(_list_texts(b))
    return out


def _cell_texts(doc: Document) -> list[str]:
    out: list[str] = []
    for b in doc.blocks:
        if isinstance(b, Table):
            out.extend(b.header)
            for row in b.rows:
                out.extend(row)
    return out


def _tables(doc: Document) -> list[Table]:
    return [b for b in doc.blocks if isinstance(b, Table)]


def _is_forbidden_char(ch: str) -> bool:
    cp = ord(ch)
    if ch in "\u200b\u200c\u200d\ufeff\u00ad":
        return True
    return (cp < 0x20 and ch not in "\n\t") or 0x7F <= cp <= 0x9F


def _assert_text_clean(s: str) -> None:
    bad = [c for c in s if _is_forbidden_char(c)]
    assert not bad, f"残留不可见 / 控制字符 {bad!r} in {s!r}"
    assert s == " ".join(s.split()), f"空白未规范化: {s!r}"  # 无连续空白、首尾无空白
    assert _TAG_RE.search(s) is None, f"残留标签或注释: {s!r}"
    assert _TAG_RE.sub("", html.unescape(s)) == s, f"再次解码 / 删除标签会改变文本: {s!r}"


# ------------------------------------------------------------------ 属性


@_SETTINGS
@given(case=dirty_documents())
def test_cleaned_text_invariants(case: tuple[Document, CleaningSettings]) -> None:
    doc, cfg = case
    out = clean_document(doc, cfg)
    noise = {p.strip().casefold() for p in cfg.noise_phrases if p.strip()}

    flow = _flow_texts(out)
    for s in flow:
        assert s, "清洗后不应残留空文本的标题 / 段落 / 列表项"
        _assert_text_clean(s)
        assert s.casefold() not in noise, f"残留噪声短语元素: {s!r}"
    for s in _cell_texts(out):  # 表格单元格允许为空串，但同样满足文本不变式
        _assert_text_clean(s)


@_SETTINGS
@given(case=dirty_documents())
def test_table_shape_unchanged(case: tuple[Document, CleaningSettings]) -> None:
    doc, cfg = case
    out = clean_document(doc, cfg)
    before, after = _tables(doc), _tables(out)
    assert len(before) == len(after)
    for tb, ta in zip(before, after):
        assert len(tb.header) == len(ta.header)
        assert len(tb.rows) == len(ta.rows)
        for rb, ra in zip(tb.rows, ta.rows):
            assert len(rb) == len(ra)


# 孤立 "<" ">" 保留：各片段之间只用真实空白分隔，片段内不构成标签形式
_iso_piece = st.one_of(_word, _tagged, _entity, _isolated)


@st.composite
def _iso_text(draw: st.DrawFn) -> tuple[str, int, int]:
    pieces = draw(st.lists(_iso_piece, min_size=1, max_size=8))
    seps = draw(st.lists(st.sampled_from(_WS_SEPS), min_size=len(pieces), max_size=len(pieces)))
    # 孤立字符的期望个数：字面或实体形式的 "<" / ">" 片段各算一个
    lt = sum(p in ("<", "&lt;", "&amp;lt;") for p in pieces)
    gt = sum(p in (">", "&gt;", "&amp;gt;") for p in pieces)
    return _join(pieces, seps), lt, gt


@_SETTINGS
@given(data=_iso_text(), kind=st.sampled_from(["paragraph", "heading", "item", "cell"]))
def test_non_tag_angle_brackets_preserved(data: tuple[str, int, int], kind: str) -> None:
    text, lt, gt = data
    if kind == "paragraph":
        doc = Document((Paragraph(text),))
    elif kind == "heading":
        doc = Document((Heading(2, text),))
    elif kind == "item":
        doc = Document((ListBlock(False, (ListItem(text),)),))
    else:
        doc = Document((Table(("h",), ((text,),)),))
    out = clean_document(doc)
    texts = _cell_texts(out)[1:] if kind == "cell" else _flow_texts(out)
    cleaned = " ".join(texts)
    assert cleaned.count("<") == lt, f"{text!r} -> {cleaned!r}"
    assert cleaned.count(">") == gt, f"{text!r} -> {cleaned!r}"


# ------------------------------------------------------------------ 示例


def test_noise_elements_removed_and_table_cells_untouched() -> None:
    doc = Document(
        (
            Heading(1, " <b>EDIT  this\u200b page</b> "),
            Paragraph("复制代码"),
            Paragraph("正文 内容"),
            ListBlock(False, (ListItem("上一页"), ListItem("保留"))),
            Table(("复制", "x"), (("下一页", ""),)),
            CodeBlock("python", "复制代码\u200b <b>"),
        )
    )
    out = clean_document(doc)
    assert out.blocks == (
        Paragraph("正文 内容"),
        ListBlock(False, (ListItem("保留"),)),
        Table(("复制", "x"), (("下一页", ""),)),
        CodeBlock("python", "复制代码\u200b <b>"),
    )


def test_plain_less_than_kept() -> None:
    out = clean_document(Document((Paragraph("a < b and c > d &amp;lt;i&amp;gt;"),)))
    assert out.blocks == (Paragraph("a < b and c > d"),)


def test_nested_entities_fully_decoded() -> None:
    out = clean_document(Document((Paragraph("x &amp;lt;b&amp;gt;y&amp;lt;/b&amp;gt; z"),)))
    assert out.blocks == (Paragraph("x y z"),)


def test_default_noise_phrases_removed_in_any_case() -> None:
    blocks = tuple(Paragraph(p.upper()) for p in DEFAULT_NOISE_PHRASES) + (Paragraph("keep"),)
    assert clean_document(Document(blocks)).blocks == (Paragraph("keep"),)
