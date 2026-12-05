"""Markdown → 结构化 Document（设计 5.2 ``parse_markdown``，需求 6.1、6.7）。

基于 markdown-it-py（``commonmark`` 预设 + ``table`` 规则）的 token 流，输出
:mod:`app.content.document` 中的 ``Heading`` / ``Paragraph`` / ``ListBlock`` / ``Table`` /
``CodeBlock``，与 ``parse_html`` 共用同一 Document 模型。

行内格式展平为纯文本：强调、链接文字、行内代码内容、图片 alt 保留，链接目标丢弃；反斜杠转义
与实体还原为字面字符（与 Printer 5.5 的转义规则互逆）。

约定（与 ``document.py``、``tests/strategies/documents.py`` 的往返约定一致）：

* **段落**：软换行与硬换行都保留为单个 ``\\n``（段落内部不会出现空行）；首尾空白去除。
* **标题 / 列表项 / 表格单元格**：单行，换行折成空格，首尾空白去除。
* **围栏代码块**：只去掉围栏内容末尾的一个 ``\\n``；info 为空映射为 ``None``，语言取 info 的首个词。
  缩进代码块同样产出 ``CodeBlock(lang=None, ...)``。
* **列表**：有序 / 无序与嵌套层级保留；有序列表的起始编号不保留。
* **表格**：保留表头与行列结构，数据行长度补齐 / 截断到表头列数；``\\|`` 还原为 ``|``。

对 Document 模型无法表达的输入采取"有损但不丢文字"的处理：

* 不启用原始 HTML（``html=False``）：``<div>`` 之类按字面文本保留，由 Content_Cleaner（5.11）
  统一删除标签。
* 引用块被拆平：其中的块作为同位置的顶层块输出。
* 水平线丢弃。
* 列表项里的非段落块（代码块、表格、标题等）移到整个顶层列表之后作为顶层块输出；
  同一列表项里的多个段落以空格连接；多个并列子列表合并为同一个 ``children``（沿用第一个的有序性）。
* 去空白后为空的标题 / 段落被丢弃（空列表项与空单元格保留，与 Document 校验一致）。

公开 API：:func:`parse_markdown`。
"""

from __future__ import annotations

from typing import Optional

from markdown_it import MarkdownIt
from markdown_it.token import Token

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

__all__ = ["parse_markdown"]

# commonmark 预设 + 表格；不启用原始 HTML，其余行为（缩进代码块、setext 标题等）保持 CommonMark。
_MD = MarkdownIt("commonmark", {"html": False}).enable("table")

_LIST_OPEN = ("bullet_list_open", "ordered_list_open")


# ---------------------------------------------------------------- 行内展平


def _flatten_children(children: list[Token], *, table_cell: bool) -> str:
    parts: list[str] = []
    for c in children:
        t = c.type
        if t in ("text", "text_special", "html_inline"):
            parts.append(c.content)
        elif t == "code_inline":
            # GFM：表格单元格内代码里的 ``\|`` 表示 ``|``
            parts.append(c.content.replace("\\|", "|") if table_cell else c.content)
        elif t in ("softbreak", "hardbreak"):
            parts.append("\n")
        elif t == "image":
            parts.append(_flatten_children(c.children or [], table_cell=table_cell))
        # em_open / strong_open / link_open 等开闭标记：丢弃，内部文字由兄弟 token 提供
    return "".join(parts)


def _inline_text(tok: Token, *, single_line: bool, table_cell: bool = False) -> str:
    text = _flatten_children(tok.children or [], table_cell=table_cell)
    if single_line:
        text = text.replace("\n", " ")
    return text.strip()


# ---------------------------------------------------------------- 块级


def _code_block(tok: Token) -> CodeBlock:
    code = tok.content
    if code.endswith("\n"):
        code = code[:-1]
    lang: Optional[str] = None
    if tok.type == "fence":
        words = tok.info.split()
        lang = words[0] if words else None
    return CodeBlock(lang=lang, code=code)


def _parse_table(tokens: list[Token], i: int) -> tuple[Optional[Table], int]:
    """``tokens[i]`` 为 ``table_open``；返回 (表格, 下一个未消费位置)。"""
    i += 1
    section = "head"
    header: list[str] = []
    rows: list[list[str]] = []
    cur: list[str] = []
    while tokens[i].type != "table_close":
        t = tokens[i]
        if t.type == "thead_open":
            section = "head"
        elif t.type == "tbody_open":
            section = "body"
        elif t.type == "tr_open":
            cur = []
        elif t.type == "inline":
            cur.append(_inline_text(t, single_line=True, table_cell=True))
        elif t.type == "tr_close":
            if section == "head":
                header = cur
            else:
                rows.append(cur)
        i += 1
    i += 1  # table_close
    if not header:
        return None, i
    n = len(header)
    fixed = tuple(tuple((r + [""] * n)[:n]) for r in rows)
    return Table(header=tuple(header), rows=fixed), i


def _parse_list(tokens: list[Token], i: int, hoisted: list[Block]) -> tuple[ListBlock, int]:
    """``tokens[i]`` 为列表开始 token；返回 (列表, 下一个未消费位置)。

    列表项内无法放进 ``ListItem`` 的块追加到 ``hoisted``。
    """
    ordered = tokens[i].type == "ordered_list_open"
    i += 1
    items: list[ListItem] = []
    while tokens[i].type == "list_item_open":
        i += 1
        texts: list[str] = []
        children: Optional[ListBlock] = None
        while tokens[i].type != "list_item_close":
            t = tokens[i]
            if t.type == "paragraph_open":
                s = _inline_text(tokens[i + 1], single_line=True)
                if s:
                    texts.append(s)
                i += 3
            elif t.type in _LIST_OPEN:
                sub, i = _parse_list(tokens, i, hoisted)
                children = sub if children is None else ListBlock(children.ordered, children.items + sub.items)
            else:
                i = _parse_block(tokens, i, hoisted)
        i += 1  # list_item_close
        items.append(ListItem(text=" ".join(texts), children=children))
    i += 1  # 列表结束 token
    return ListBlock(ordered=ordered, items=tuple(items)), i


def _parse_block(tokens: list[Token], i: int, out: list[Block]) -> int:
    """解析 ``tokens[i]`` 开始的一个块，返回下一个未消费位置。"""
    t = tokens[i]
    ty = t.type
    if ty == "heading_open":
        text = _inline_text(tokens[i + 1], single_line=True)
        if text:
            out.append(Heading(level=int(t.tag[1]), text=text))
        return i + 3
    if ty == "paragraph_open":
        text = _inline_text(tokens[i + 1], single_line=False)
        if text:
            out.append(Paragraph(text=text))
        return i + 3
    if ty in _LIST_OPEN:
        hoisted: list[Block] = []
        lb, i = _parse_list(tokens, i, hoisted)
        out.append(lb)
        out.extend(hoisted)
        return i
    if ty == "table_open":
        table, i = _parse_table(tokens, i)
        if table is not None:
            out.append(table)
        return i
    if ty in ("fence", "code_block"):
        out.append(_code_block(t))
        return i + 1
    if t.nesting == 1:
        # blockquote 及其他容器：内部块平铺到当前层
        i += 1
        while tokens[i].nesting != -1:
            i = _parse_block(tokens, i, out)
        return i + 1
    # hr 等自闭合 token：丢弃
    return i + 1


def parse_markdown(text: str) -> Document:
    """把 Markdown 文本解析为 :class:`Document`（``meta`` 为空 ``DocMeta()``）。"""
    tokens = _MD.parse(text)
    out: list[Block] = []
    i = 0
    while i < len(tokens):
        i = _parse_block(tokens, i, out)
    return Document(blocks=tuple(out))
