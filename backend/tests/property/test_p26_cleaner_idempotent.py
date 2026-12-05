"""属性 26：清洗保留代码块且幂等。

对任意结构化 Document（文本中随机混入零宽字符、软连字符、控制字符、不间断空格、全角空格、
嵌套实体、HTML 标签与注释、孤立的 ``<`` ``>``、噪声短语及其大小写变体，甚至空文本元素），
``clean_document`` 不改变任何代码块的语言标注与代码文本（逐字符相同），并且
``clean(clean(doc))`` 与 ``clean(doc)`` 等价。

**Validates: Requirements 22.7**
"""

from __future__ import annotations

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
    doc_diff,
    validate_document,
)
from app.settings.schema import DEFAULT_NOISE_PHRASES, CleaningSettings
from tests.strategies.documents import fix_adjacent_lists

_SETTINGS = settings(max_examples=300, deadline=None)

# ------------------------------------------------------------------ "脏"文本策略

_DIRTY_FRAGMENTS = st.sampled_from(
    [
        "\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad",  # 零宽 / 软连字符
        "\x01", "\x07", "\x08", "\x0b", "\x0c", "\x1f", "\x7f", "\x85", "\x9f",  # 控制字符
        "\u00a0", "\u3000", " ", "  ", "\t", "\n", "\n\n",  # 空白
        "&amp;lt;", "&amp;amp;lt;", "&lt;b&gt;", "&amp;lt;b&amp;gt;", "&amp;", "&nbsp;", "&#60;i&#62;", "&copy;",
        "<b>", "</b>", "<p>", "</p>", "<br/>", "<!-- c -->", "<!---->", '<a href="x">', "</a>", "<script>", "</div >",
        "<", ">", "a < b", "x > y", "<<", ">>", "<3", "< b >", "<>", "<1>",  # 孤立 / 非标签形式的尖括号
    ]
)
_TEXT_CHARS = st.one_of(
    st.characters(whitelist_categories=("Lu", "Ll", "Nd"), max_codepoint=0x24F),
    st.characters(min_codepoint=0x4E00, max_codepoint=0x9FFF),
    st.sampled_from(list(",.;:!?-_()&#;")),
)
_WORDS = st.text(_TEXT_CHARS, min_size=1, max_size=6)


def _noise_variants() -> st.SearchStrategy[str]:
    base = st.sampled_from(list(DEFAULT_NOISE_PHRASES) + ["Copy", "share", "ADVERTISEMENT"])
    case = st.sampled_from([str, str.upper, str.lower, str.title])
    pad = st.sampled_from(["", " ", "\u200b", "\u00a0", "<b>", "&amp;nbsp;"])
    return st.builds(lambda b, c, l, r: l + c(b) + r, base, case, pad, pad)


_PIECE = st.one_of(_WORDS, _WORDS, _DIRTY_FRAGMENTS, _DIRTY_FRAGMENTS, _noise_variants())


def dirty_text(*, single_line: bool = False) -> st.SearchStrategy[str]:
    """可能为空或全空白的脏文本（不保证合法 Document）。"""
    text = st.lists(_PIECE, max_size=8).map("".join)
    return text.map(lambda s: s.replace("\n", " ")) if single_line else text


# ------------------------------------------------------------------ 块 / 文档策略

# 合法语言标注：非空、不含空白与反引号（含 <b>、&amp; 等看似需清洗的内容，验证 lang 也不被改写）
_CODE_LANG = st.one_of(
    st.none(),
    st.text(st.characters(blacklist_categories=("Cs", "Z", "Cc"), blacklist_characters="`"), min_size=1, max_size=8),
    st.sampled_from(["python", "C++", "<b>", "&amp;", "\u200bjs"]),
)
# 代码文本：故意含 HTML、实体、零宽字符、控制字符、首尾空白与空文本（Document 层面仅禁 \r 与 \x00）
_CODE_TEXT = st.one_of(
    st.just(""),
    st.lists(_PIECE, max_size=8).map("".join),
    st.text(st.characters(blacklist_categories=("Cs",), blacklist_characters="\r\x00"), max_size=40),
)


def _list_item(children: st.SearchStrategy[ListBlock | None]) -> st.SearchStrategy[ListItem]:
    return st.builds(ListItem, text=dirty_text(single_line=True), children=children)


def _list_blocks() -> st.SearchStrategy[ListBlock]:
    leaf = st.builds(
        ListBlock, ordered=st.booleans(), items=st.lists(_list_item(st.none()), max_size=3).map(tuple)
    )
    return st.recursive(
        leaf,
        lambda inner: st.builds(
            ListBlock,
            ordered=st.booleans(),
            items=st.lists(_list_item(st.one_of(st.none(), inner)), max_size=3).map(tuple),
        ),
        max_leaves=6,
    )


def _tables() -> st.SearchStrategy[Table]:
    cell = dirty_text(single_line=True)

    @st.composite
    def build(draw: st.DrawFn) -> Table:
        cols = draw(st.integers(1, 3))
        header = tuple(draw(st.lists(cell, min_size=cols, max_size=cols)))
        rows = tuple(draw(st.lists(st.tuples(*[cell] * cols), max_size=3)))
        return Table(header, rows)

    return build()


def _blocks() -> st.SearchStrategy[Block]:
    code = st.builds(CodeBlock, lang=_CODE_LANG, code=_CODE_TEXT)
    return st.one_of(
        st.builds(Heading, st.integers(1, 6), dirty_text(single_line=True)),
        st.builds(Paragraph, dirty_text()),
        _list_blocks(),
        _tables(),
        code,
        code,
    )


def dirty_documents() -> st.SearchStrategy[Document]:
    return st.lists(_blocks(), max_size=8).map(lambda bs: Document(tuple(bs)))


def dirty_documents_valid_adjacency() -> st.SearchStrategy[Document]:
    """相邻顶层列表有序性不同的脏文档（贴近真实解析器输出）。"""
    return st.lists(_blocks(), max_size=8).map(lambda bs: Document(fix_adjacent_lists(bs)))


_documents = st.one_of(dirty_documents(), dirty_documents_valid_adjacency())


def _code_blocks(doc: Document) -> list[CodeBlock]:
    return [b for b in doc.blocks if isinstance(b, CodeBlock)]


# ------------------------------------------------------------------ 属性


@_SETTINGS
@given(doc=_documents)
def test_code_blocks_preserved_verbatim(doc: Document) -> None:
    cleaned = clean_document(doc)
    before, after = _code_blocks(doc), _code_blocks(cleaned)
    assert len(before) == len(after)
    for b, a in zip(before, after):
        assert a.lang == b.lang
        assert a.code == b.code  # 逐字符相同


@_SETTINGS
@given(doc=_documents)
def test_clean_is_idempotent(doc: Document) -> None:
    once = clean_document(doc)
    twice = clean_document(once)
    assert doc_diff(once, twice) is None
    assert twice == once  # 比等价更严：结构与文本完全相同


@_SETTINGS
@given(doc=_documents)
def test_cleaned_document_is_valid_and_second_pass_preserves_code(doc: Document) -> None:
    once = clean_document(doc)
    assert validate_document(once) == []
    twice = clean_document(once)
    assert _code_blocks(twice) == _code_blocks(doc)


@_SETTINGS
@given(
    doc=_documents,
    phrases=st.lists(st.one_of(_noise_variants(), _WORDS), min_size=1, max_size=4),
)
def test_idempotent_and_code_preserved_with_custom_noise_phrases(doc: Document, phrases: list[str]) -> None:
    cfg = CleaningSettings(noise_phrases=tuple(phrases))
    once = clean_document(doc, cfg)
    twice = clean_document(once, cfg)
    assert twice == once
    assert _code_blocks(once) == _code_blocks(doc)
