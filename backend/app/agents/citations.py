"""引用抽取（需求 11.1、11.2、11.5；设计 Property 21）。

``extract_citations`` 解析回复中的 ``[n]`` 标记，结合检索上下文的 Parent 列表，
生成"引用来源列表"。该列表既是 SSE ``citations`` 事件的 ``items``，
也是 ``citations`` 快照表（``message_citations``）的写入内容。

解析口径（设计文档只规定 ``[n]`` 与 1..m 的有效范围，下列细节为本模块的取舍）：

- **只匹配纯数字方括号** ``[n]``，``n`` 为不带前导零的十进制整数，数字仅限 ASCII ``0-9``。
  ``[1][3]`` 视为两个标记；``[1,2]``、``[1-3]``、``[a]``、``[-1]``、``[ 1 ]``、
  ``[01]``、``[１]``（全角数字）都不是合法标记，直接忽略。
  这与设计中 Answer_Agent 提示词的约定（多个来源写 ``[1][3]``）一致。
- **不排除代码块 / 行内代码 / Markdown 链接**：设计 Property 21 对"任意回复文本"
  逐字扫描 ``[n]``，没有为代码区域设例外，因此行内代码、围栏代码块中的 ``[1]``
  以及 ``[1](url)`` 里的 ``[1]`` 只要编号落在 1..m 内就照常计入。
  ``[text](url)`` 中 ``text`` 非纯数字，本来就不会匹配。
  若前端渲染器对代码区域不生成角标，最多是多出一条未被正文角标引用的来源，
  不会出现"角标指向不存在的来源"。
- **无效编号**（0、超出 1..m、超长数字串）不进入列表；负数与非数字根本不匹配。
- **半截回复**（停止生成导致末尾为 ``[``、``[1``、``[1]`` 之前被截断等）不会匹配，
  也不会抛出异常；只有完整闭合的 ``[n]`` 才计入。
- **m 为 0**（直接回答路径、检索无结果 / 失败）时恒返回空列表。
- 有效编号去重后按升序输出；每个编号对应一个 Parent，因此同一 Document 的
  不同 Parent 分别成条。
- 条目 ``title`` 为 ``None`` 或仅含空白时，以原文 URL 作为标题。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from app.retrieval.types import ContextParent

__all__ = ["Citation", "extract_citations", "find_citation_numbers"]

# 纯数字方括号；数字为 0 或不带前导零的整数（仅 ASCII）。
_MARKER_RE = re.compile(r"\[(0|[1-9][0-9]*)\]")

# 超过该位数的编号必然大于任何现实的 Parent 数，直接视为无效，
# 避免对超长数字串做 int() 转换（Python 对超长整数转换有位数上限）。
_MAX_DIGITS = 9


@dataclass(frozen=True, slots=True)
class Citation:
    """一条引用来源，字段与 SSE ``citations`` 事件的 item、快照表一致。

    - ``n``：引用编号；
    - ``parent_chunk_id``：Parent_Chunk 标识；
    - ``title``：文档标题，为空时已替换为原文 URL；
    - ``site``：来源站点；
    - ``url``：原文 URL；
    - ``content``：Parent 原文（快照）。
    """

    n: int
    parent_chunk_id: str
    title: str
    site: str
    url: str
    content: str

    def to_dict(self) -> dict[str, str | int]:
        """转为 SSE 事件 / 持久化使用的字典。"""
        return asdict(self)


def find_citation_numbers(answer: str) -> list[int]:
    """按出现顺序返回回复中所有 ``[n]`` 标记的编号（不去重、不校验范围）。"""
    numbers: list[int] = []
    for match in _MARKER_RE.finditer(answer):
        digits = match.group(1)
        if len(digits) > _MAX_DIGITS:
            continue
        numbers.append(int(digits))
    return numbers


def extract_citations(answer: str, parents: Sequence[ContextParent]) -> list[Citation]:
    """从回复文本中抽取引用来源列表。

    ``parents`` 为检索上下文的 Parent 列表，``m = len(parents)``，有效编号为 1..m。
    返回按编号升序、去重后的 ``Citation`` 列表；``m == 0`` 或没有有效标记时返回空列表。
    """
    m = len(parents)
    if m == 0 or not answer:
        return []

    by_number = {parent.number: parent for parent in parents}
    valid = sorted({n for n in find_citation_numbers(answer) if 1 <= n <= m and n in by_number})

    citations: list[Citation] = []
    for n in valid:
        parent = by_number[n]
        title = parent.title
        if title is None or not title.strip():
            title = parent.url
        citations.append(
            Citation(
                n=n,
                parent_chunk_id=parent.parent_chunk_id,
                title=title,
                site=parent.site,
                url=parent.url,
                content=parent.content,
            )
        )
    return citations
