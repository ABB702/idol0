"""评测与执行轨迹接口（任务 14.4；需求 8.4、17.8、17.11、17.12、18.7、19.4）。

- ``POST /api/messages/{id}/evaluate``  手动评测 / 重新评测（沿用已有评测输入；直接回答用空上下文），202；
- ``GET  /api/evaluations/stats``       最近 7 天与 30 天的平均分与样本数（无数据时 ``averages`` 各值为 ``null``）；
- ``GET  /api/messages/{id}/trace``     该回复的执行轨迹（路由、检索查询、命中、rerank 分数、各步耗时）。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Request
from tzlocal import get_localzone

from app.api._deps import error, pool_of, service_of
from app.db import chat_repo, eval_repo
from app.trace import fetch_trace

router = APIRouter(tags=["evaluations"])


def _window(w: eval_repo.WindowStats) -> dict[str, Any]:
    return {
        "days": w.days,
        "count": w.count,
        "averages": {k: (None if v is None else f"{v:.2f}") for k, v in w.averages.items()},
    }


@router.post("/messages/{message_id}/evaluate", status_code=202)
async def evaluate(message_id: str, request: Request) -> dict[str, Any]:
    service = service_of(request, "evaluation_service")
    state = await service.evaluate_message(message_id)
    if state == "not_found":
        raise error(404, "message_not_found", "消息不存在")
    if state == "not_replyable":
        raise error(409, "not_evaluable", "只能评测已完整生成的回复")
    if state == "already_running":
        raise error(409, "already_running", "该回复正在评测中")
    return {"state": "running"}


@router.get("/evaluations/stats")
async def stats(request: Request) -> dict[str, Any]:
    tz = get_localzone()
    now = datetime.now(tz)
    async with pool_of(request).connection() as conn:
        result = await eval_repo.get_stats(conn, now, tz)
    return {"last_7_days": _window(result.last_7_days), "last_30_days": _window(result.last_30_days)}


@router.get("/messages/{message_id}/trace")
async def trace(message_id: str, request: Request) -> dict[str, Any]:
    pool = pool_of(request)
    async with pool.connection() as conn:
        message = await chat_repo.get_message(conn, message_id)
    if message is None:
        raise error(404, "message_not_found", "消息不存在")
    found = await fetch_trace(pool, message_id, "chat")
    if found is None:
        return {"message_id": message_id, "trace": None, "steps": []}
    return {
        "message_id": message_id,
        "trace": {"id": str(found["id"]), "created_at": found["created_at"].isoformat()},
        "steps": [
            {
                "idx": s["idx"],
                "name": s["name"],
                "started_at": s["started_at"].isoformat(),
                "duration_ms": s["duration_ms"],
                "status": s["status"],
                "error": s["error"],
                "detail": s["detail"],
            }
            for s in found["steps"]
        ],
    }
