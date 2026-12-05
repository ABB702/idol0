"""会话接口（任务 14.3；需求 3.3、3.5、3.10、4.7、11.7、17.8–17.15）。

- ``GET    /api/conversations``                 列表（最后更新时间倒序）；
- ``POST   /api/conversations``                 新建（``{"title"?}``，缺省"新会话"）；
- ``PATCH  /api/conversations/{id}``            重命名（标题 1–50 字符）；
- ``DELETE /api/conversations/{id}``            删除会话及其消息、引用快照与评测；
- ``GET    /api/conversations/{id}/messages``   消息列表，含回答路径、路由来源、引用快照与评测状态。

评测状态 ``evaluation``：``{"state": "running|completed|failed|not_evaluated", "reason"?, "result"?}``。
``not_evaluated`` 的 ``reason``：``no_context``（直接回答，可手动评测）、``incomplete``（回复未完成）、
``pending``（知识库回复尚未开始评测）。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from app.agents.validation import ContentValidationError, validate_title
from app.api._deps import error, pool_of
from app.db import chat_repo, eval_repo
from app.db.chat_repo import Conversation, Message
from app.graphs.eval_graph import result_payload

router = APIRouter(tags=["conversations"])

DEFAULT_TITLE = "新会话"


def conversation_dict(c: Conversation) -> dict[str, Any]:
    return {
        "id": c.id,
        "title": c.title,
        "created_at": c.created_at.isoformat(),
        "updated_at": c.updated_at.isoformat(),
    }


def _validation_error(exc: ContentValidationError):
    return error(400, "invalid_title", str(exc), reason=exc.reason, max_length=exc.max_length)


def evaluation_dict(message: Message, record: eval_repo.EvaluationRecord | None) -> dict[str, Any] | None:
    if message.role != "assistant":
        return None
    if record is not None:
        out: dict[str, Any] = {"state": record.status}
        if record.result is not None:
            out["result"] = result_payload(record.result)
        return out
    if message.status != "completed":
        return {"state": "not_evaluated", "reason": "incomplete"}
    if message.answer_path == "direct":
        return {"state": "not_evaluated", "reason": "no_context"}
    return {"state": "not_evaluated", "reason": "pending"}


def message_dict(m: Message, citations: list[Any], record: eval_repo.EvaluationRecord | None) -> dict[str, Any]:
    return {
        "id": m.id,
        "seq": m.seq,
        "conversation_id": m.conversation_id,
        "role": m.role,
        "content": m.content,
        "created_at": m.created_at.isoformat(),
        "reply_to": m.reply_to,
        "status": m.status,
        "answer_path": m.answer_path,
        "route_source": m.route_source,
        "retrieval_status": m.retrieval_status,
        "error_category": m.error_category,
        "error_message": m.error_message,
        "citations": [c.to_dict() for c in citations],
        "evaluation": evaluation_dict(m, record),
    }


@router.get("/conversations")
async def list_conversations(request: Request) -> dict[str, Any]:
    async with pool_of(request).connection() as conn:
        items = await chat_repo.list_conversations(conn)
    return {"conversations": [conversation_dict(c) for c in items]}


@router.post("/conversations", status_code=201)
async def create_conversation(request: Request, body: dict[str, Any] | None = None) -> dict[str, Any]:
    title = (body or {}).get("title", DEFAULT_TITLE)
    try:
        validate_title(title if isinstance(title, str) else "")
    except ContentValidationError as exc:
        raise _validation_error(exc) from exc
    async with pool_of(request).connection() as conn:
        return conversation_dict(await chat_repo.create_conversation(conn, title))


@router.patch("/conversations/{conversation_id}")
async def rename_conversation(conversation_id: str, request: Request, body: dict[str, Any]) -> dict[str, Any]:
    title = body.get("title")
    try:
        validate_title(title if isinstance(title, str) else "")
    except ContentValidationError as exc:
        raise _validation_error(exc) from exc
    async with pool_of(request).connection() as conn:
        updated = await chat_repo.rename_conversation(conn, conversation_id, title)
    if updated is None:
        raise error(404, "conversation_not_found", "会话不存在")
    return conversation_dict(updated)


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: str, request: Request) -> None:
    async with pool_of(request).connection() as conn:
        if not await chat_repo.delete_conversation(conn, conversation_id):
            raise error(404, "conversation_not_found", "会话不存在")


@router.get("/conversations/{conversation_id}/messages")
async def list_messages(conversation_id: str, request: Request) -> dict[str, Any]:
    async with pool_of(request).connection() as conn:
        if await chat_repo.get_conversation(conn, conversation_id) is None:
            raise error(404, "conversation_not_found", "会话不存在")
        messages = await chat_repo.list_messages(conn, conversation_id)
        citations = await chat_repo.get_citations_by_conversation(conn, conversation_id)
        evaluations = await eval_repo.list_evaluations_by_conversation(conn, conversation_id)
    return {
        "messages": [message_dict(m, citations.get(m.id, []), evaluations.get(m.id)) for m in messages]
    }
