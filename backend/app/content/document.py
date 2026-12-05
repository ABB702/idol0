"""结构化 Document 模型、合法性校验与等价判定（设计 5.2，需求 6.1、6.7）。

文本字段是纯文本：行内格式（强调、链接、行内代码）在解析时展平，行内代码内容保留，
链接目标不保留。模型本身不依赖 Markdown / HTML 解析库，Printer（5.5）、md_parser（5.6）、
HTML 解析器（5.7）与 Cleaner（5.11）共用同一组冻结数据类。

合法 Document（:func:`validate_document`）既包含设计文档列出的条件
（文本去空白后非空、标题单行、表格每行列数等于表头列数、相邻顶层列表有序性不同），
也包含"Markdown 往返才有意义"所需的最小结构约束：

* 标题 / 列表项 / 表格单元格是单行且首尾无空白；
* 段落内部不含空行（否则重新解析会拆成两个段落）；
* 代码块语言标注不含空白与反引号，代码文本不含 ``\\r`` 与 ``\\x00``
  （markdown-it 会把它们规范化，无法逐字符还原）。

不属于 Document 等价比较的内容：``meta``（Markdown 不携带元数据）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Union

__all__ = [
    "Heading",
    "Paragraph",
    "ListItem",
    "ListBlock",
    "Table",
    "CodeBlock",
    "Block",
    "DocMeta",
    "Document",
    "validate_document",
    "is_valid_document",
    "doc_diff",
    "doc_equivalent",
    "normalize_ws",
]


@dataclass(frozen=True)
class Heading:
    level: int  # 1..6
    text: str


@dataclass(frozen=True)
class Paragraph:
    text: str


@dataclass(frozen=True)
class ListItem:
    text: str
    children: Optional["ListBlock"] = None


@dataclass(frozen=True)
class ListBlock:
    ordered: bool
    items: tuple[ListItem, ...]


@dataclass(frozen=True)
class Table:
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class CodeBlock:
    lang: Optional[str]  # 原文无语言标注时为 None（空串不合法）
    code: str


Block = Union[Heading, Paragraph, ListBlock, Table, CodeBlock]


@dataclass(frozen=True)
class DocMeta:
    """文档元数据；页面未提供的字段为 None。``published_at`` 为 ISO 8601 字符串。"""

    title: Optional[str] = None
    author: Optional[str] = None
    published_at: Optional[str] = None
    source_url: Optional[str] = None
    source_site: Optional[str] = None


@dataclass(frozen=True)
class Document:
    blocks: tuple[Block, ...]
    meta: DocMeta = field(default_factory=DocMeta)


# ---------------------------------------------------------------- 合法性校验

_BLANK_LINE_RE = re.compile(r"\n[ \t\r\f\v]*\n")


def _blank(s: str) -> bool:
    return not s.strip()


def _single_line(s: str) -> bool:
    return "\n" not in s and "\r" not in s


def _check_inline_text(s: object, where: str, errs: list[str], *, allow_empty: bool = False) -> None:
    """标题 / 列表项 / 表格单元格：单行、首尾无空白（空串仅在 allow_empty 时合法）。"""
    if not isinstance(s, str):
        errs.append(f"{where}: 文本必须是 str")
        return
    if not allow_empty and _blank(s):
        errs.append(f"{where}: 文本去空白后为空")
    if not _single_line(s):
        errs.append(f"{where}: 文本必须单行")
    elif s != s.strip():
        errs.append(f"{where}: 文本首尾不得有空白")


def _check_list(lb: object, where: str, errs: list[str]) -> None:
    if not isinstance(lb, ListBlock):
        errs.append(f"{where}: 应为 ListBlock")
        return
    if not isinstance(lb.ordered, bool):
        errs.append(f"{where}: ordered 必须是 bool")
    if not isinstance(lb.items, tuple):
        errs.append(f"{where}: items 必须是 tuple")
        return
    if not lb.items:
        errs.append(f"{where}: 列表不能为空")
    for i, item in enumerate(lb.items):
        w = f"{where}.items[{i}]"
        if not isinstance(item, ListItem):
            errs.append(f"{w}: 应为 ListItem")
            continue
        _check_inline_text(item.text, w, errs)
        if item.children is not None:
            _check_list(item.children, f"{w}.children", errs)


def _check_table(t: Table, where: str, errs: list[str]) -> None:
    if not isinstance(t.header, tuple) or not isinstance(t.rows, tuple):
        errs.append(f"{where}: header / rows 必须是 tuple")
        return
    if not t.header:
        errs.append(f"{where}: 表头不能为空")
    for j, cell in enumerate(t.header):
        _check_inline_text(cell, f"{where}.header[{j}]", errs, allow_empty=True)
    for i, row in enumerate(t.rows):
        if not isinstance(row, tuple):
            errs.append(f"{where}.rows[{i}]: 必须是 tuple")
            continue
        if len(row) != len(t.header):
            errs.append(f"{where}.rows[{i}]: 列数 {len(row)} 不等于表头列数 {len(t.header)}")
        for j, cell in enumerate(row):
            _check_inline_text(cell, f"{where}.rows[{i}][{j}]", errs, allow_empty=True)


def _check_code(c: CodeBlock, where: str, errs: list[str]) -> None:
    if c.lang is not None:
        if not isinstance(c.lang, str) or not c.lang:
            errs.append(f"{where}: lang 必须为 None 或非空 str")
        elif re.search(r"[\s`]", c.lang):
            errs.append(f"{where}: lang 不得含空白或反引号")
    if not isinstance(c.code, str):
        errs.append(f"{where}: code 必须是 str")
    elif "\r" in c.code or "\x00" in c.code:
        errs.append(f"{where}: code 不得含 \\r 或 \\x00")


def validate_document(doc: Document) -> list[str]:
    """返回全部违规描述；空列表表示合法。"""
    errs: list[str] = []
    if not isinstance(doc, Document) or not isinstance(doc.blocks, tuple):
        return ["Document.blocks 必须是 tuple"]
    prev_list: Optional[ListBlock] = None
    for i, b in enumerate(doc.blocks):
        where = f"blocks[{i}]"
        if isinstance(b, Heading):
            if isinstance(b.level, bool) or not isinstance(b.level, int) or not 1 <= b.level <= 6:
                errs.append(f"{where}: 标题层级必须在 1..6")
            _check_inline_text(b.text, where, errs)
        elif isinstance(b, Paragraph):
            if not isinstance(b.text, str):
                errs.append(f"{where}: 文本必须是 str")
            elif _blank(b.text):
                errs.append(f"{where}: 文本去空白后为空")
            elif _BLANK_LINE_RE.search(b.text.strip()):
                errs.append(f"{where}: 段落内部不得含空行")
        elif isinstance(b, ListBlock):
            _check_list(b, where, errs)
            if prev_list is not None and prev_list.ordered == b.ordered:
                errs.append(f"{where}: 相邻顶层列表的有序性必须不同")
        elif isinstance(b, Table):
            _check_table(b, where, errs)
        elif isinstance(b, CodeBlock):
            _check_code(b, where, errs)
        else:
            errs.append(f"{where}: 未知块类型 {type(b).__name__}")
        prev_list = b if isinstance(b, ListBlock) else None
    return errs


def is_valid_document(doc: Document) -> bool:
    return not validate_document(doc)


# ---------------------------------------------------------------- 等价判定


def normalize_ws(s: str) -> str:
    """合并连续空白字符为单个空格并去首尾空白（段落等价比较使用）。"""
    return " ".join(s.split())


def _diff_list(a: ListBlock, b: ListBlock, where: str) -> Optional[str]:
    if a.ordered != b.ordered:
        return f"{where}: 列表有序性不同 ({a.ordered} vs {b.ordered})"
    if len(a.items) != len(b.items):
        return f"{where}: 列表项数量不同 ({len(a.items)} vs {len(b.items)})"
    for i, (x, y) in enumerate(zip(a.items, b.items)):
        w = f"{where}.items[{i}]"
        if normalize_ws(x.text) != normalize_ws(y.text):
            return f"{w}: 列表项文本不同 ({x.text!r} vs {y.text!r})"
        if (x.children is None) != (y.children is None):
            return f"{w}: 嵌套层级不同（一侧无子列表）"
        if x.children is not None and y.children is not None:
            d = _diff_list(x.children, y.children, f"{w}.children")
            if d:
                return d
    return None


def _diff_block(a: Block, b: Block, where: str) -> Optional[str]:
    if type(a) is not type(b):
        return f"{where}: 块类型不同 ({type(a).__name__} vs {type(b).__name__})"
    if isinstance(a, Heading):
        assert isinstance(b, Heading)
        if a.level != b.level:
            return f"{where}: 标题层级不同 ({a.level} vs {b.level})"
        if normalize_ws(a.text) != normalize_ws(b.text):
            return f"{where}: 标题文本不同 ({a.text!r} vs {b.text!r})"
    elif isinstance(a, Paragraph):
        assert isinstance(b, Paragraph)
        if normalize_ws(a.text) != normalize_ws(b.text):
            return f"{where}: 段落文本不同 ({a.text!r} vs {b.text!r})"
    elif isinstance(a, ListBlock):
        assert isinstance(b, ListBlock)
        return _diff_list(a, b, where)
    elif isinstance(a, Table):
        assert isinstance(b, Table)
        if len(a.rows) != len(b.rows):
            return f"{where}: 表格行数不同 ({len(a.rows)} vs {len(b.rows)})"
        if len(a.header) != len(b.header):
            return f"{where}: 表格列数不同 ({len(a.header)} vs {len(b.header)})"
        if a.header != b.header:
            return f"{where}: 表头文本不同 ({a.header!r} vs {b.header!r})"
        for i, (ra, rb) in enumerate(zip(a.rows, b.rows)):
            if len(ra) != len(rb):
                return f"{where}.rows[{i}]: 列数不同 ({len(ra)} vs {len(rb)})"
            if ra != rb:
                return f"{where}.rows[{i}]: 单元格文本不同 ({ra!r} vs {rb!r})"
    elif isinstance(a, CodeBlock):
        assert isinstance(b, CodeBlock)
        if a.lang != b.lang:
            return f"{where}: 代码块语言不同 ({a.lang!r} vs {b.lang!r})"
        if a.code != b.code:
            return f"{where}: 代码文本不同 ({a.code!r} vs {b.code!r})"
    return None


def doc_diff(a: Document, b: Document) -> Optional[str]:
    """返回两个 Document 第一处不等价的描述；等价返回 None。

    比较规则（需求 6.7）：元素数量、顺序与类型一致；标题层级一致；列表有序性与嵌套层级
    一致；表格行数、列数与各单元格文本逐字符一致；代码块语言与代码文本逐字符一致；
    段落文本在合并连续空白后一致。标题与列表项文本同样按"合并连续空白"比较
    （比规格更严，往返不应改变它们）。``meta`` 不参与比较。
    """
    if len(a.blocks) != len(b.blocks):
        return f"元素数量不同 ({len(a.blocks)} vs {len(b.blocks)})"
    for i, (x, y) in enumerate(zip(a.blocks, b.blocks)):
        d = _diff_block(x, y, f"blocks[{i}]")
        if d:
            return d
    return None


def doc_equivalent(a: Document, b: Document) -> bool:
    return doc_diff(a, b) is None
