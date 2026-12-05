"""生成"合法 Document"的 hypothesis 策略（任务 5.4，供属性 P7、P8、P25、P26 等复用）。

策略生成的每个 Document 都满足 ``app.content.document.validate_document``，并且被设计成
**对 Markdown 往返友好**：``parse_markdown(print_markdown(doc))`` 应与 ``doc`` 等价（需求 6.7）。
为此策略主动避开会破坏往返的输入，约定如下（Printer 5.5 / md_parser 5.6 可据此实现）：

* **相邻顶层列表有序性必须不同**（设计 5.2）：先随机生成，再由 :func:`fix_adjacent_lists`
  翻转与前一个列表有序性相同的列表。嵌套列表不受此限制。
* **每层列表至多 4 项**：Printer 对有序列表嵌套用 3 空格缩进，仅适用于 ``1.``…``9.``；
  从 ``10.`` 起内容缩进变成 4，策略不触及这个边界（Printer 如需支持更长列表需另行处理）。
* **所有单行文本（标题、列表项、表格单元格）与段落中每一行都以字母或汉字开头**，
  因此不会出现行首的 ``-``、``+``、``*``、``#``、``>``、``1.``、``===``、四空格缩进、围栏等
  会改变块类型的标记；文本首尾无空白、不含连续空格、不含换行（段落除外）。
* **默认字母表不含 Markdown 特殊字符**：``\\ * _ ` # [ ] < > | & ~ $``，因此标题不会遇到
  ``# 标题 #`` 的结尾井号，表格单元格不会遇到 ``|``，也不会出现实体（``&amp;``）与行内 HTML。
  需要压测转义逻辑时传 ``stress_escapes=True``：此时**只有段落**会引入这些特殊字符（含行首标记
  ``# > - + * 1.`` 等），验证 Printer 的段落转义；``&`` 仍不使用（设计的转义清单不含实体）。
* **段落**：可含单个 ``\\n``（软换行）以及 1–3 个空格的连续空白（检验"合并连续空白后一致"），
  但没有空行、没有行尾空格（避免硬换行）、没有首尾空白。
* **表格**：1–4 列，0–3 个数据行；表头单元格非空，数据行单元格可为空串；
  单元格是单行、无首尾空白。
* **代码块**：语言标注为 ``None`` 或 ``[a-z][a-z0-9+#-]{0,9}``；代码文本非空，含缩进（空格、制表符）、
  空行、结尾换行，以及反引号 / 波浪线构成的整行（检验围栏长度取"最长连续反引号数 + 1"）；
  不含 ``\\r``、``\\x00``。
* 文档元数据不参与往返，策略随机生成仅用于覆盖 ``DocMeta``。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

from hypothesis import strategies as st

from app.content.document import (
    Block,
    CodeBlock,
    DocMeta,
    Document,
    Heading,
    ListBlock,
    ListItem,
    Paragraph,
    Table,
)

__all__ = [
    "plain_line",
    "paragraph_text",
    "headings",
    "paragraphs",
    "list_blocks",
    "tables",
    "code_blocks",
    "blocks",
    "doc_metas",
    "fix_adjacent_lists",
    "documents",
]

# ------------------------------------------------------------------ 文本

_LETTER = st.one_of(
    st.characters(whitelist_categories=("Lu", "Ll"), max_codepoint=0x24F),
    st.characters(min_codepoint=0x4E00, max_codepoint=0x9FFF),
)
_DIGIT = st.sampled_from("0123456789")
_PUNCT = st.sampled_from(list(",.;?!()/+-=:@%^'\"，。！？、；：（）"))
_BODY_CHAR = st.one_of(_LETTER, _LETTER, _DIGIT, _PUNCT)

# 压测转义：仅用于段落，出现在词中间 / 行首
_SPECIAL = st.sampled_from(list("\\*_`#[]<>|~"))
_STRESS_BODY_CHAR = st.one_of(_LETTER, _DIGIT, _PUNCT, _SPECIAL, _SPECIAL)
_STRESS_FIRST = st.one_of(
    _LETTER,
    st.sampled_from(["#", "##", ">", "-", "+", "*", "_", "`", "[", "<", "|", "~", "\\", "1.", "2)", "---", "***", "```"]),
)


def _word(first: st.SearchStrategy[str], body: st.SearchStrategy[str]) -> st.SearchStrategy[str]:
    return st.builds(lambda f, rest: f + "".join(rest), first, st.lists(body, max_size=6))


_plain_word = _word(_LETTER, _BODY_CHAR)
_stress_word = _word(_STRESS_FIRST, _STRESS_BODY_CHAR)


def plain_line(max_words: int = 5) -> st.SearchStrategy[str]:
    """单行安全文本：词以单个空格连接，首字符为字母 / 汉字，首尾无空白。"""
    return st.lists(_plain_word, min_size=1, max_size=max_words).map(" ".join)


def paragraph_text(stress_escapes: bool = False, max_words: int = 8) -> st.SearchStrategy[str]:
    """段落文本：词之间用 1–3 个空格或单个换行连接（行首总是词首）。"""
    word = _stress_word if stress_escapes else _plain_word
    sep = st.sampled_from([" ", " ", "  ", "   ", "\n"])
    return st.lists(st.tuples(sep, word), min_size=0, max_size=max_words).flatmap(
        lambda tail: word.map(lambda head: head + "".join(s + w for s, w in tail))
    )


# ------------------------------------------------------------------ 块


def headings() -> st.SearchStrategy[Heading]:
    return st.builds(Heading, level=st.integers(1, 6), text=plain_line())


def paragraphs(stress_escapes: bool = False) -> st.SearchStrategy[Paragraph]:
    return st.builds(Paragraph, text=paragraph_text(stress_escapes))


def list_blocks(max_leaves: int = 8) -> st.SearchStrategy[ListBlock]:
    """有序 / 无序、可嵌套的列表；每层 1–4 项（有序列表远小于 10 项）。"""

    def items(child: st.SearchStrategy[Optional[ListBlock]]) -> st.SearchStrategy[tuple[ListItem, ...]]:
        item = st.builds(ListItem, text=plain_line(max_words=3), children=child)
        return st.lists(item, min_size=1, max_size=4).map(tuple)

    leaf = st.builds(ListBlock, ordered=st.booleans(), items=items(st.none()))
    return st.recursive(
        leaf,
        lambda inner: st.builds(
            ListBlock, ordered=st.booleans(), items=items(st.one_of(st.none(), inner))
        ),
        max_leaves=max_leaves,
    )


def tables() -> st.SearchStrategy[Table]:
    cell = plain_line(max_words=2)

    @st.composite
    def build(draw: st.DrawFn) -> Table:
        cols = draw(st.integers(1, 4))
        header = tuple(draw(st.lists(cell, min_size=cols, max_size=cols)))
        row = st.tuples(*[st.one_of(st.just(""), cell, cell) for _ in range(cols)])
        rows = tuple(draw(st.lists(row, max_size=3)))
        return Table(header=header, rows=rows)

    return build()


_LANG = st.from_regex(r"[a-z][a-z0-9+#-]{0,9}", fullmatch=True)
_CODE_CHAR = st.one_of(
    _LETTER,
    _DIGIT,
    st.sampled_from(list(" \t`~#|\\<>&*_[]-$.,;:(){}=+/\"'!?")),
)
_CODE_LINE = st.one_of(
    st.just(""),
    st.builds(
        lambda indent, chars: " " * indent + "".join(chars),
        st.integers(0, 8),
        st.lists(_CODE_CHAR, min_size=1, max_size=20),
    ),
    st.sampled_from(["```", "````", "``", "`", "~~~", "   ```"]),
)


def code_blocks() -> st.SearchStrategy[CodeBlock]:
    code = st.lists(_CODE_LINE, min_size=1, max_size=6).map("\n".join).filter(bool)
    return st.builds(CodeBlock, lang=st.one_of(st.none(), _LANG), code=code)


def blocks(stress_escapes: bool = False) -> st.SearchStrategy[Block]:
    return st.one_of(
        headings(),
        paragraphs(stress_escapes),
        paragraphs(stress_escapes),
        list_blocks(),
        tables(),
        code_blocks(),
    )


# ------------------------------------------------------------------ 文档


def fix_adjacent_lists(bs: list[Block] | tuple[Block, ...]) -> tuple[Block, ...]:
    """翻转与前一个顶层列表有序性相同的列表，使相邻顶层列表有序性必不相同。"""
    out: list[Block] = []
    for b in bs:
        if isinstance(b, ListBlock) and out and isinstance(out[-1], ListBlock) and out[-1].ordered == b.ordered:
            b = replace(b, ordered=not b.ordered)
        out.append(b)
    return tuple(out)


def doc_metas() -> st.SearchStrategy[DocMeta]:
    maybe = lambda s: st.one_of(st.none(), s)  # noqa: E731
    return st.builds(
        DocMeta,
        title=maybe(plain_line()),
        author=maybe(plain_line(max_words=2)),
        published_at=maybe(st.datetimes().map(lambda d: d.isoformat())),
        source_url=maybe(st.just("https://example.com/post/1")),
        source_site=maybe(st.just("example.com")),
    )


def documents(
    *,
    min_blocks: int = 0,
    max_blocks: int = 8,
    stress_escapes: bool = False,
    with_meta: bool = True,
) -> st.SearchStrategy[Document]:
    """合法且往返友好的 Document。

    ``stress_escapes=True`` 时段落文本含 Markdown 特殊字符与行首标记，用于压测 Printer 转义；
    ``with_meta=False`` 时元数据为空 ``DocMeta()``。
    """
    return st.builds(
        Document,
        blocks=st.lists(blocks(stress_escapes), min_size=min_blocks, max_size=max_blocks).map(fix_adjacent_lists),
        meta=doc_metas() if with_meta else st.just(DocMeta()),
    )
