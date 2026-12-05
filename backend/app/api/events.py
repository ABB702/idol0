"""全局事件流 ``GET /api/events``（任务 14.2；需求 21.17 等）。

转发 EventBus 的全部事件（``model_state``、``model_progress``、``build_progress``、``update_status``、
``update_failed``、``report_ready``、``eval_status``、``log_write_failed``、``embedding_paused``），
SSE 帧格式为 ``event: <type>\\ndata: <JSON>\\n\\n``；空闲 15 秒发送一次 ``: ping`` 保活。
总线关闭（优雅关闭）时流结束，不会拖住进程退出。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.events import EventBus

router = APIRouter(tags=["events"])

KEEPALIVE_SECONDS = 15.0
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


async def event_stream(bus: EventBus, request: Request, keepalive: float = KEEPALIVE_SECONDS) -> AsyncIterator[str]:
    sub = bus.subscribe()
    try:
        yield ": connected\n\n"
        while True:
            try:
                event = await asyncio.wait_for(sub.get(), keepalive)
            except TimeoutError:
                if await request.is_disconnected():
                    return
                yield ": ping\n\n"
                continue
            if event is None:
                return
            yield event.to_sse()
    finally:
        sub.close()


@router.get("/events")
async def events(request: Request) -> StreamingResponse:
    return StreamingResponse(
        event_stream(request.app.state.event_bus, request),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
