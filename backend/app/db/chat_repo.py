"""会话与消息仓储（需求 3.3、3.5、3.9、4.7、11.7）。

所有函数接收一条 ``psycopg.AsyncConnection``（连接池取出的连接或测试事务连接），手写 SQL；
多语句操作各自包在 ``conn.transaction()`` 中（外层已有事务时退化为 SAVEPOINT），
因此既可单独调用，也可被服务层放进更大的事务。

约定：

- 标题经 :func:`app.agents.validation.validate_title` 校验并存储去首尾空白后的文本（1–50 字符）；
  用户消息经 :func:`validate_message` 校验（1–8000 字符）；回复内容不限制（被停止时可为空串）。
- 时间戳统一用 ``clock_timestamp()``：同一事务内多次写入也能得到严格递增的时间，
  使"按最后更新时间倒序"在事务内同样稳定。会话的 ``updated_at`` 在重命名、保存 / 更新 / 替换消息时刷新。
- ``seq`` 是消息的稳定排序键。重试时新回复沿用失败回复的 ``seq``（``OVERRIDING SYSTEM VALUE``），
  因此替换后回复仍排在原来的位置，而不是被排到后续消息之后。
- 删除会话经外键 ``ON DELETE CASCADE`` 连带删除消息、引用快照与评测。
- 引用快照不引用 documents / parent_chunks，文档之后被删除或更新也不影响历史回复。
- 回复通过 ``reply_to`` 指向其用户消息；回答路径 / 路由来源 / 检索状态 / 错误类别随回复一同保存。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Optional

import psycopg

from app.agents.citations import Citation
from app.agents.history import DEFAULT_MAX_TURNS, HistoryMessage, Turn, build_history
from app.agents.validation import validate_message, validate_title

__all__ = [
    "ChatRepoError",
    "Conversation",
    "ConversationNotFound",
    "Message",
    "MessageNotFound",
    "ReplyNotReplaceable",
    "create_conversation",
    "delete_conversation",
    "finalize_reply",
    "get_citations",
    "get_citations_by_conversation",
    "get_conversation",
    "get_history",
    "get_message",
    "list_conversations",
    "list_messages",
    "rename_conversation",
    "replace_failed_reply",
    "save_citations",
    "save_message",
]

_ROLES: Final = frozenset({"user", "assistant"})
_STATUSES: Final = frozenset({"generating", "completed", "interrupted", "failed"})
_ANSWER_PATHS: Final = frozenset({"direct", "kb"})
_ROUTE_SOURCES: Final = frozenset({"router", "forced", "fallback"})
_RETRIEVAL_STATUSES: Final = frozenset({"ok", "empty", "failed"})


class ChatRepoError(Exception):
    """仓储层错误基类。"""


class ConversationNotFound(ChatRepoError, LookupError):
    """会话不存在。"""

    def __init__(self, conversation_id: str) -> None:
        super().__init__(f"会话不存在：{conversation_id}")
        self.conversation_id = conversation_id


class MessageNotFound(ChatRepoError, LookupError):
    """消息不存在。"""

    def __init__(self, message_id: str) -> None:
        super().__init__(f"消息不存在：{message_id}")
        self.message_id = message_id


class ReplyNotReplaceable(ChatRepoError):
    """重试只能替换"生成状态为 failed 的回复"；其它情况（不存在、非回复、状态不符）抛出本异常。"""

    def __init__(self, message_id: str, reason: str) -> None:
        super().__init__(f"无法替换回复 {message_id}：{reason}")
        self.message_id = message_id
        self.reason = reason


@dataclass(frozen=True, slots=True)
class Conversation:
    id: str
    title: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class Message:
    """messages 表的一行。用户消息只有 role / content / created_at 有意义，其余字段为 ``None``。"""

    id: str
    seq: int
    conversation_id: str
    role: str
    content: str
    created_at: datetime
    reply_to: Optional[str] = None
    status: Optional[str] = None
    answer_path: Optional[str] = None
    route_source: Optional[str] = None
    retrieval_status: Optional[str] = None
    error_category: Optional[str] = None
    error_message: Optional[str] = None


_CONVERSATION_COLUMNS = "id::text, title, created_at, updated_at"
_MESSAGE_COLUMNS = (
    "id::text, seq, conversation_id::text, role, content, created_at, reply_to::text,"
    " status, answer_path, route_source, retrieval_status, error_category, error_message"
)


def _conversation(row: tuple) -> Conversation:
    return Conversation(*row)


def _message(row: tuple) -> Message:
    return Message(*row)


def _check_choice(name: str, value: Optional[str], allowed: frozenset[str]) -> None:
    if value is not None and value not in allowed:
        raise ValueError(f"{name} 取值非法：{value!r}（允许：{sorted(allowed)}）")


def _check_reply_fields(
    *,
    status: Optional[str],
    answer_path: Optional[str],
    route_source: Optional[str],
    retrieval_status: Optional[str],
) -> None:
    _check_choice("status", status, _STATUSES)
    _check_choice("answer_path", answer_path, _ANSWER_PATHS)
    _check_choice("route_source", route_source, _ROUTE_SOURCES)
    _check_choice("retrieval_status", retrieval_status, _RETRIEVAL_STATUSES)


# --------------------------------------------------------------------------- 会话


async def create_conversation(conn: psycopg.AsyncConnection, title: str) -> Conversation:
    """新建会话；标题不合法时抛出 ``ContentValidationError``。"""
    normalized = validate_title(title)
    cur = await conn.execute(
        "INSERT INTO conversations (title, created_at, updated_at)"
        " VALUES (%s, clock_timestamp(), clock_timestamp())"
        f" RETURNING {_CONVERSATION_COLUMNS}",
        (normalized,),
    )
    return _conversation(await cur.fetchone())  # type: ignore[arg-type]


async def get_conversation(conn: psycopg.AsyncConnection, conversation_id: str) -> Optional[Conversation]:
    cur = await conn.execute(
        f"SELECT {_CONVERSATION_COLUMNS} FROM conversations WHERE id = %s::uuid",  # type: ignore[arg-type]
        (conversation_id,),
    )
    row = await cur.fetchone()
    return _conversation(row) if row else None


async def list_conversations(conn: psycopg.AsyncConnection) -> list[Conversation]:
    """按最后更新时间倒序（相同时间按创建时间、再按 id 倒序，保证顺序确定）。"""
    cur = await conn.execute(
        f"SELECT {_CONVERSATION_COLUMNS} FROM conversations"  # type: ignore[arg-type]
        " ORDER BY updated_at DESC, created_at DESC, id DESC"
    )
    return [_conversation(row) for row in await cur.fetchall()]


async def rename_conversation(
    conn: psycopg.AsyncConnection, conversation_id: str, title: str
) -> Optional[Conversation]:
    """重命名并刷新最后更新时间；会话不存在返回 ``None``，标题不合法抛出 ``ContentValidationError``。"""
    normalized = validate_title(title)
    cur = await conn.execute(
        "UPDATE conversations SET title = %s, updated_at = clock_timestamp()"
        f" WHERE id = %s::uuid RETURNING {_CONVERSATION_COLUMNS}",  # type: ignore[arg-type]
        (normalized, conversation_id),
    )
    row = await cur.fetchone()
    return _conversation(row) if row else None


async def delete_conversation(conn: psycopg.AsyncConnection, conversation_id: str) -> bool:
    """删除会话及其全部消息、引用快照与评测（外键级联）；返回是否删除了会话。"""
    cur = await conn.execute(
        "DELETE FROM conversations WHERE id = %s::uuid RETURNING id", (conversation_id,)
    )
    return await cur.fetchone() is not None


async def _touch_conversation(conn: psycopg.AsyncConnection, conversation_id: str) -> None:
    cur = await conn.execute(
        "UPDATE conversations SET updated_at = clock_timestamp() WHERE id = %s::uuid RETURNING id",
        (conversation_id,),
    )
    if await cur.fetchone() is None:
        raise ConversationNotFound(conversation_id)


# --------------------------------------------------------------------------- 消息


async def save_message(
    conn: psycopg.AsyncConnection,
    conversation_id: str,
    role: str,
    content: str,
    *,
    reply_to: Optional[str] = None,
    status: Optional[str] = None,
    answer_path: Optional[str] = None,
    route_source: Optional[str] = None,
    retrieval_status: Optional[str] = None,
    error_category: Optional[str] = None,
    error_message: Optional[str] = None,
) -> Message:
    """保存一条消息并刷新会话的最后更新时间。

    - ``role='user'``：内容经 ``validate_message`` 校验并以去首尾空白后的文本存储；不得带 ``reply_to`` 与回复字段。
    - ``role='assistant'``：必须带 ``reply_to``（同一会话内的用户消息）；``status`` 缺省为 ``generating``。

    会话不存在抛出 :class:`ConversationNotFound`；参数组合非法抛出 ``ValueError``。
    """
    if role not in _ROLES:
        raise ValueError(f"role 取值非法：{role!r}（允许：{sorted(_ROLES)}）")
    _check_reply_fields(
        status=status, answer_path=answer_path, route_source=route_source, retrieval_status=retrieval_status
    )
    if role == "user":
        if reply_to is not None or any(
            v is not None
            for v in (status, answer_path, route_source, retrieval_status, error_category, error_message)
        ):
            raise ValueError("用户消息不能带 reply_to 或回复相关字段")
        content = validate_message(content)
    else:
        if reply_to is None:
            raise ValueError("回复消息必须指定 reply_to（所属用户消息）")
        if status is None:
            status = "generating"

    async with conn.transaction():
        await _touch_conversation(conn, conversation_id)
        if reply_to is not None:
            await _require_user_message(conn, conversation_id, reply_to)
        cur = await conn.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at, reply_to, status,"
            " answer_path, route_source, retrieval_status, error_category, error_message)"
            " VALUES (%s::uuid, %s, %s, clock_timestamp(), %s::uuid, %s, %s, %s, %s, %s, %s)"
            f" RETURNING {_MESSAGE_COLUMNS}",  # type: ignore[arg-type]
            (
                conversation_id,
                role,
                content,
                reply_to,
                status,
                answer_path,
                route_source,
                retrieval_status,
                error_category,
                error_message,
            ),
        )
        return _message(await cur.fetchone())  # type: ignore[arg-type]


async def _require_user_message(
    conn: psycopg.AsyncConnection, conversation_id: str, message_id: str
) -> None:
    cur = await conn.execute(
        "SELECT 1 FROM messages WHERE id = %s::uuid AND conversation_id = %s::uuid AND role = 'user'",
        (message_id, conversation_id),
    )
    if await cur.fetchone() is None:
        raise ValueError(f"reply_to 必须是同一会话内的用户消息：{message_id}")


async def get_message(conn: psycopg.AsyncConnection, message_id: str) -> Optional[Message]:
    cur = await conn.execute(
        f"SELECT {_MESSAGE_COLUMNS} FROM messages WHERE id = %s::uuid",  # type: ignore[arg-type]
        (message_id,),
    )
    row = await cur.fetchone()
    return _message(row) if row else None


async def list_messages(conn: psycopg.AsyncConnection, conversation_id: str) -> list[Message]:
    """会话内全部消息，按 ``seq`` 升序。"""
    cur = await conn.execute(
        f"SELECT {_MESSAGE_COLUMNS} FROM messages WHERE conversation_id = %s::uuid"  # type: ignore[arg-type]
        " ORDER BY seq",
        (conversation_id,),
    )
    return [_message(row) for row in await cur.fetchall()]


async def finalize_reply(
    conn: psycopg.AsyncConnection,
    message_id: str,
    *,
    content: str,
    status: str,
    answer_path: Optional[str] = None,
    route_source: Optional[str] = None,
    retrieval_status: Optional[str] = None,
    error_category: Optional[str] = None,
    error_message: Optional[str] = None,
) -> Message:
    """回复生成结束（完成 / 已中断 / 失败）时一次性写入内容、状态、路径、来源与错误信息。

    所有回复字段都被整体覆盖（未传入的置空）。目标不是回复消息时抛出 :class:`MessageNotFound`。
    """
    _check_reply_fields(
        status=status, answer_path=answer_path, route_source=route_source, retrieval_status=retrieval_status
    )
    if status is None:
        raise ValueError("status 不能为空")
    async with conn.transaction():
        cur = await conn.execute(
            "UPDATE messages SET content = %s, status = %s, answer_path = %s, route_source = %s,"
            " retrieval_status = %s, error_category = %s, error_message = %s"
            f" WHERE id = %s::uuid AND role = 'assistant' RETURNING {_MESSAGE_COLUMNS}",  # type: ignore[arg-type]
            (
                content,
                status,
                answer_path,
                route_source,
                retrieval_status,
                error_category,
                error_message,
                message_id,
            ),
        )
        row = await cur.fetchone()
        if row is None:
            raise MessageNotFound(message_id)
        message = _message(row)
        await _touch_conversation(conn, message.conversation_id)
        return message


async def replace_failed_reply(
    conn: psycopg.AsyncConnection,
    failed_reply_id: str,
    *,
    content: str = "",
    status: str = "generating",
    answer_path: Optional[str] = None,
    route_source: Optional[str] = None,
    retrieval_status: Optional[str] = None,
    error_category: Optional[str] = None,
    error_message: Optional[str] = None,
) -> Message:
    """重试：在同一事务内删除失败回复（连带其引用快照与评测），并为同一条用户消息插入新回复。

    新回复获得新的 ``id``，沿用失败回复的 ``seq``（位置不变）。目标必须是 ``status='failed'`` 的回复，
    否则抛出 :class:`ReplyNotReplaceable`，不改动任何数据。
    """
    _check_reply_fields(
        status=status, answer_path=answer_path, route_source=route_source, retrieval_status=retrieval_status
    )
    async with conn.transaction():
        cur = await conn.execute(
            "SELECT seq, conversation_id::text, reply_to::text, role, status FROM messages"
            " WHERE id = %s::uuid FOR UPDATE",
            (failed_reply_id,),
        )
        row = await cur.fetchone()
        if row is None:
            raise ReplyNotReplaceable(failed_reply_id, "消息不存在")
        seq, conversation_id, reply_to, role, old_status = row
        if role != "assistant" or reply_to is None:
            raise ReplyNotReplaceable(failed_reply_id, "不是回复消息")
        if old_status != "failed":
            raise ReplyNotReplaceable(failed_reply_id, f"生成状态为 {old_status}，只能替换失败的回复")

        await conn.execute("DELETE FROM messages WHERE id = %s::uuid", (failed_reply_id,))
        await _touch_conversation(conn, conversation_id)
        cur = await conn.execute(
            "INSERT INTO messages (seq, conversation_id, role, content, created_at, reply_to, status,"
            " answer_path, route_source, retrieval_status, error_category, error_message)"
            " OVERRIDING SYSTEM VALUE"
            " VALUES (%s, %s::uuid, 'assistant', %s, clock_timestamp(), %s::uuid, %s, %s, %s, %s, %s, %s)"
            f" RETURNING {_MESSAGE_COLUMNS}",  # type: ignore[arg-type]
            (
                seq,
                conversation_id,
                content,
                reply_to,
                status,
                answer_path,
                route_source,
                retrieval_status,
                error_category,
                error_message,
            ),
        )
        return _message(await cur.fetchone())  # type: ignore[arg-type]


# --------------------------------------------------------------------------- 引用快照


async def save_citations(
    conn: psycopg.AsyncConnection, message_id: str, citations: Iterable[Citation]
) -> None:
    """写入某条回复的引用快照；先清除该消息已有的快照，因此重复调用是幂等的整体替换。

    ``Citation.title`` 已由抽取逻辑在标题为空时替换为 URL，原样存入 ``doc_title``。
    编号重复会违反 ``UNIQUE (message_id, n)`` 并回滚整个写入。
    """
    items = sorted(citations, key=lambda c: c.n)
    async with conn.transaction():
        await conn.execute("DELETE FROM citations WHERE message_id = %s::uuid", (message_id,))
        if not items:
            return
        async with conn.cursor() as cur:
            await cur.executemany(
                "INSERT INTO citations (message_id, n, parent_chunk_id, doc_title, source_site,"
                " source_url, content) VALUES (%s::uuid, %s, %s::uuid, %s, %s, %s, %s)",
                [
                    (message_id, c.n, c.parent_chunk_id, c.title, c.site, c.url, c.content)
                    for c in items
                ],
            )


def _citation(row: tuple) -> Citation:
    n, parent_chunk_id, title, site, url, content = row
    return Citation(
        n=n,
        parent_chunk_id=parent_chunk_id,
        title=title if title is not None else url,
        site=site,
        url=url,
        content=content,
    )


_CITATION_COLUMNS = "n, parent_chunk_id::text, doc_title, source_site, source_url, content"


async def get_citations(conn: psycopg.AsyncConnection, message_id: str) -> list[Citation]:
    """某条回复的引用快照，按编号升序。"""
    cur = await conn.execute(
        f"SELECT {_CITATION_COLUMNS} FROM citations WHERE message_id = %s::uuid ORDER BY n",  # type: ignore[arg-type]
        (message_id,),
    )
    return [_citation(row) for row in await cur.fetchall()]


async def get_citations_by_conversation(
    conn: psycopg.AsyncConnection, conversation_id: str
) -> dict[str, list[Citation]]:
    """会话内所有回复的引用快照（``message_id -> 按编号升序的列表``），供消息列表一次取回；无引用的消息不出现。"""
    cur = await conn.execute(
        f"SELECT c.message_id::text, c.n, c.parent_chunk_id::text, c.doc_title, c.source_site,"  # type: ignore[arg-type]
        " c.source_url, c.content FROM citations c JOIN messages m ON m.id = c.message_id"
        " WHERE m.conversation_id = %s::uuid ORDER BY c.message_id, c.n",
        (conversation_id,),
    )
    result: dict[str, list[Citation]] = {}
    for message_id, *rest in await cur.fetchall():
        result.setdefault(message_id, []).append(_citation(tuple(rest)))
    return result


# --------------------------------------------------------------------------- 历史


async def get_history(
    conn: psycopg.AsyncConnection,
    conversation_id: str,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    before_seq: Optional[int] = None,
) -> list[Turn]:
    """会话最近 ``max_turns`` 轮历史（口径见 :func:`app.agents.history.build_history`）。

    ``before_seq`` 给定时只考虑 ``seq`` 小于它的消息（例如用当前用户消息的 seq，排除本次提问及之后的内容）。
    """
    cur = await conn.execute(
        "SELECT id::text, seq, role, content, reply_to::text, status FROM messages"
        " WHERE conversation_id = %s::uuid AND (%s::bigint IS NULL OR seq < %s::bigint) ORDER BY seq",
        (conversation_id, before_seq, before_seq),
    )
    messages: Sequence[HistoryMessage] = [
        HistoryMessage(id=i, seq=s, role=r, content=c, reply_to=rt, status=st)  # type: ignore[arg-type]
        for i, s, r, c, rt, st in await cur.fetchall()
    ]
    return build_history(messages, max_turns)
