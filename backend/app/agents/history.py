"""会话历史窗口（需求 3.4、4.1；设计 Property 5）。

口径（与 design.md "会话上下文" 及 Property 5 一致）：

- 1 轮 = 1 条用户消息及其对应的 1 条回复；回复通过 ``reply_to`` 指向所属用户消息。
- 全部消息按 ``seq`` 排序；轮次按其用户消息的 ``seq`` 排序，保持原有先后顺序。
- 只纳入生成状态为 ``completed`` / ``interrupted`` 的回复及其用户消息；
  ``failed`` / ``generating`` 的回复及其所属轮次（含用户消息）不进入上下文。
- 没有任何回复的用户消息（例如正在处理的当前这条）不构成完整的一轮，不纳入。
- 取最近 ``min(r, max_turns)`` 轮；不足 ``max_turns`` 轮时使用全部轮次。
- 若同一条用户消息存在多条合格回复（例如重试后的遗留数据），取 ``seq`` 最大的一条。

本模块是纯函数，不依赖数据库。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, Optional

DEFAULT_MAX_TURNS = 10

Role = Literal["user", "assistant"]
MessageStatus = Literal["generating", "completed", "interrupted", "failed"]

# 可进入上下文的回复状态
INCLUDED_STATUSES: frozenset[str] = frozenset({"completed", "interrupted"})


@dataclass(frozen=True, slots=True)
class HistoryMessage:
    """messages 表中构造历史所需的字段子集。

    ``reply_to`` 仅回复消息使用，指向所属用户消息的 ``id``；
    ``status`` 仅回复消息使用，用户消息可为 ``None``。
    """

    id: str
    seq: int
    role: Role
    content: str
    reply_to: Optional[str] = None
    status: Optional[MessageStatus] = None


@dataclass(frozen=True, slots=True)
class Turn:
    """一轮对话：用户消息文本与对应的回复文本（ChatState.history 的元素）。"""

    user: str
    assistant: str


def build_history(
    messages: Iterable[HistoryMessage], max_turns: int = DEFAULT_MAX_TURNS
) -> list[Turn]:
    """从会话消息构造最近 ``max_turns`` 轮历史，按先后顺序返回。"""
    if max_turns < 0:
        raise ValueError("max_turns 不能为负数")
    if max_turns == 0:
        return []

    ordered = sorted(messages, key=lambda m: m.seq)
    users = {m.id: m for m in ordered if m.role == "user"}

    # 每条用户消息选取 seq 最大的合格回复（ordered 已升序，后者覆盖前者）
    replies: dict[str, HistoryMessage] = {}
    for m in ordered:
        if (
            m.role == "assistant"
            and m.status in INCLUDED_STATUSES
            and m.reply_to is not None
            and m.reply_to in users
        ):
            replies[m.reply_to] = m

    turns = [
        Turn(user=u.content, assistant=replies[u.id].content)
        for u in users.values()  # users 按 seq 升序插入
        if u.id in replies
    ]
    return turns[-max_turns:]
