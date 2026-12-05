"""聊天接口（任务 14.3；需求 2.10、3.1、3.6、3.7、3.9、3.10、4.7、11.7）。

- ``POST /api/conversations/{id}/messages``  ``{"content", "force_retrieval"?}``，SSE 响应；
- ``POST /api/messages/{id}/stop``           停止生成（2 秒内保存部分内容，状态"已中断"）；
- ``POST /api/messages/{id}/retry``          重试失败的回复，SSE 响应。

SSE 事件：``meta``、``route``、``retrieval``、``token``、``citations``、``done``、``error``；
空闲 15 秒发送 ``: ping`` 注释保活。流开始之前的失败用普通 JSON 错误响应：
消息为空 / 超长 → 400 ``invalid_message``；未配置 API Key → 400 ``api_key_missing``；会话不存在 → 404；
目标回复不是失败状态 → 409。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.agents.validation import ContentValidationError
from app.api._deps import error, service_of
from app.api.events import SSE_HEADERS
from app.chat_service import ApiKeyMissing, ChatEvent, ChatService
from app.db.chat_repo import ConversationNotFound, ReplyNotReplaceable

router = APIRouter(tags=["chat"])


def sse_frame(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


async def _frames(stream: AsyncIterator[ChatEvent | None]) -> AsyncIterator[str]:
    try:
        async for item in stream:
            yield ": ping\n\n" if item is None else sse_frame(*item)
    finally:
        aclose = getattr(stream, "aclose", None)
        if aclose is not None:
            await aclose()  # 客户端断开时让服务保存已生成的部分


def _response(stream: AsyncIterator[ChatEvent | None]) -> StreamingResponse:
    return StreamingResponse(_frames(stream), media_type="text/event-stream", headers=SSE_HEADERS)


@router.post("/conversations/{conversation_id}/messages")
async def send_message(conversation_id: str, request: Request, body: dict[str, Any]) -> StreamingResponse:
    service: ChatService = service_of(request, "chat_service")
    content = body.get("content")
    try:
        stream = await service.send(
            conversation_id,
            content if isinstance(content, str) else "",
            force_retrieval=bool(body.get("force_retrieval", False)),
        )
    except ContentValidationError as exc:
        raise error(400, "invalid_message", str(exc), reason=exc.reason, max_length=exc.max_length) from exc
    except ApiKeyMissing as exc:
        raise error(400, "api_key_missing", str(exc)) from exc
    except ConversationNotFound as exc:
        raise error(404, "conversation_not_found", "会话不存在") from exc
    return _response(stream)


@router.post("/messages/{message_id}/stop")
async def stop_generation(message_id: str, request: Request) -> dict[str, Any]:
    service: ChatService = service_of(request, "chat_service")
    return {"stopped": await service.stop(message_id)}


@router.post("/messages/{message_id}/retry")
async def retry_message(message_id: str, request: Request) -> StreamingResponse:
    service: ChatService = service_of(request, "chat_service")
    try:
        stream = await service.retry(message_id)
    except ApiKeyMissing as exc:
        raise error(400, "api_key_missing", str(exc)) from exc
    except ReplyNotReplaceable as exc:
        raise error(409, "not_retryable", str(exc)) from exc
    return _response(stream)
