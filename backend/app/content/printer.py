"""Document_Printer：把结构化 Document 打印为规范化 Markdown（设计 5.2，需求 6.5、6.6）。

:func:`print_markdown` 是纯函数：不读时间、不用随机数、不修改入参，同一 Document 多次调用
得到逐字符相同的文本。输出格式与 md_parser（5.6）的往返约定一致：

* 标题：``#`` 重复 ``level`` 次 + 空格 + 文本。
* 段落：逐行去首尾空白后转义（见下），行与行之间保留单个 ``\\n``。
* 列表：无序 ``- ``，有序 ``1. ``、``2. `` 顺序编号；嵌套子列表缩进到父项内容起始列
  （无序 2 空格；有序 ``1.``–``9.`` 为 3 空格，``10.`` 起随标记宽度增长为 4 空格，
  这样子列表仍属于父项）。
* 表格：表头行 + 分隔行 ``| --- |`` + 数据行；单元格中的 ``|`` 转义、换行替换为空格。
* 代码块：围栏为反引号，长度 = max(3, 代码中最长连续反引号数 + 1)；格式为
  「围栏+语言 ``\\n`` + code + ``\\n`` + 围栏」，无语言时不写语言；代码逐字符输出。
* 块间：一个空行（``\\n\\n``）；输出末尾不追加换行，空 Document 输出空串。

转义策略（标题 / 段落 / 列表项 / 表格单元格里的纯文本）：

* 行内特殊字符 ``\\ * _ ` # [ ] < > | ~`` 在任意位置都加反斜杠。这些字符都是 ASCII 标点，
  反斜杠转义后重新解析得到原字符。``#`` 与 ``~`` 虽然只在行首 / 行尾才有块级含义，
  这里统一转义以保持规则简单。
* ``&`` 不整体转义；只有形如实体引用的 ``&name;`` / ``&#123;`` / ``&#x1F;`` 才转义 ``&``，
  避免重新解析时被解码成别的字符。
* 行首（去掉前导空白后）的块级标记：``-``、``+``、``=``（列表 / 分隔线 / setext 下划线）
  与 ``数字.`` / ``数字)``（有序列表）在行首补反斜杠。``* # > _ ` ~ [ <`` 等已被上面的规则覆盖。
* 标题、列表项、表格单元格应是单行文本；若含换行，打印时按空白合并为空格。
  表格单元格不做行首转义（单元格内行首标记没有块级含义）。

不处理非法 Document：相邻顶层列表有序性相同会在重新解析时被合并，属于
:func:`app.content.document.validate_document` 应拒绝的输入，这里不做补偿。
"""

from __future__ import annotations

import re

from app.content.document import (
    Block,
    CodeBlock,
    Document,
    Heading,
    ListBlock,
    Paragraph,
    Table,
)

__all__ = ["print_markdown", "escape_inline"]

_INLINE_SPECIAL = frozenset("\\*_`[]<>|#~")
_ENTITY_RE = re.compile(r"&(?:#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]{0,31});")
_LEADING_ORDERED_RE = re.compile(r"^([0-9]+)([.)])")
_BACKTICK_RUN_RE = re.compile(r"`+")


def escape_inline(text: str) -> str:
    """转义行内特殊字符与实体形式的 ``&``（不处理行首块级标记）。"""
    out: list[str] = []
    for i, ch in enumerate(text):
        if ch in _INLINE_SPECIAL:
            out.append("\\" + ch)
        elif ch == "&" and _ENTITY_RE.match(text, i):
            out.append("\\&")
        else:
            out.append(ch)
    return "".join(out)


def _escape_line_start(line: str) -> str:
    """对已做过行内转义的一行，转义行首会改变块类型的标记。"""
    if not line:
        return line
    if line[0] in "-+=":
        return "\\" + line
    m = _LEADING_ORDERED_RE.match(line)
    if m:
        return line[: m.end(1)] + "\\" + line[m.end(1) :]
    return line


def _single_line(text: str) -> str:
    return " ".join(text.split())


def _escape_line(line: str) -> str:
    return _escape_line_start(escape_inline(line))


def _print_paragraph(p: Paragraph) -> str:
    text = p.text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.strip() for ln in text.split("\n")]
    return "\n".join(_escape_line(ln) for ln in lines if ln)


def _print_heading(h: Heading) -> str:
    if isinstance(h.level, bool) or not isinstance(h.level, int) or not 1 <= h.level <= 6:
        raise ValueError(f"标题层级必须在 1..6，实际为 {h.level!r}")
    return "#" * h.level + " " + escape_inline(_single_line(h.text))


def _print_list(lb: ListBlock, indent: str = "") -> list[str]:
    lines: list[str] = []
    for i, item in enumerate(lb.items):
        marker = f"{i + 1}. " if lb.ordered else "- "
        lines.append(indent + marker + _escape_line(_single_line(item.text)))
        if item.children is not None:
            lines.extend(_print_list(item.children, indent + " " * len(marker)))
    return lines


def _print_cell(cell: str) -> str:
    return escape_inline(_single_line(cell))


def _print_table_row(cells: tuple[str, ...]) -> str:
    return "| " + " | ".join(_print_cell(c) for c in cells) + " |"


def _print_table(t: Table) -> str:
    lines = [_print_table_row(t.header), "| " + " | ".join("---" for _ in t.header) + " |"]
    lines.extend(_print_table_row(row) for row in t.rows)
    return "\n".join(lines)


def _print_code(c: CodeBlock) -> str:
    longest = max((len(m.group()) for m in _BACKTICK_RUN_RE.finditer(c.code)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{c.lang or ''}\n{c.code}\n{fence}"


def _print_block(b: Block) -> str:
    if isinstance(b, Heading):
        return _print_heading(b)
    if isinstance(b, Paragraph):
        return _print_paragraph(b)
    if isinstance(b, ListBlock):
        return "\n".join(_print_list(b))
    if isinstance(b, Table):
        return _print_table(b)
    if isinstance(b, CodeBlock):
        return _print_code(b)
    raise ValueError(f"未知块类型: {type(b).__name__}")


def print_markdown(doc: Document) -> str:
    """把 Document 打印为 Markdown；块之间以一个空行分隔，输出末尾不加换行。"""
    return "\n\n".join(_print_block(b) for b in doc.blocks)
