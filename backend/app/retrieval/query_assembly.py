"""检索查询列表组装（纯函数）。

对应需求 8.2、8.3、8.6 与设计 6.1：
- 第 1 条为未经任何修改的原始问题；
- 改写查询丢弃空白与超过 200 字符的项、与原始问题文本完全相同的项、列表内重复项；
- 按返回顺序最多保留 2 条改写，总条数 1–3。
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal, NamedTuple

MAX_REWRITE_LENGTH = 200
MAX_REWRITES = 2


class QueryItem(NamedTuple):
    """单条检索查询：文本与类型（原始问题 / 改写查询）。"""

    text: str
    kind: Literal["original", "rewrite"]


def assemble_queries(original: str, rewrites: Iterable[str] | None) -> list[QueryItem]:
    """组装检索查询列表。

    改写查询保持其原文不做修改（仅用去首尾空白后是否为空来判定空白项）。
    改写调用失败、超时或全部无效时，返回仅含原始问题的列表。
    """
    result = [QueryItem(original, "original")]
    seen = {original}
    kept = 0
    for candidate in rewrites or ():
        if kept >= MAX_REWRITES:
            break
        if not isinstance(candidate, str):
            continue
        if not candidate.strip():
            continue
        if len(candidate) > MAX_REWRITE_LENGTH:
            continue
        if candidate in seen:
            continue
        seen.add(candidate)
        result.append(QueryItem(candidate, "rewrite"))
        kept += 1
    return result
