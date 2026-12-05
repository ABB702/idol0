"""更新记录接口（任务 14.5；需求 13.5、13.7、13.9、13.10）。

- ``GET  /api/updates``      更新记录（每日更新与首次构建，开始时间倒序），可用 ``kind`` / ``limit`` 过滤；
- ``POST /api/updates/run``  立即执行每日更新，5 秒内触发；不满足条件返回 409 与原因码
  ``already_done_today``（带 ``completed_at``）、``initial_not_done``、``embedding_not_ready``、``task_running``。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from app.api._deps import error, pool_of, service_of
from app.api.kb import _run_dict
from app.db import update_repo
from app.update.scheduler import ManualTriggerRejected

router = APIRouter(tags=["updates"])


@router.get("/updates")
async def list_updates(request: Request, kind: str | None = None, limit: int = 50) -> dict[str, Any]:
    if kind not in (None, "daily", "initial"):
        raise error(422, "invalid_kind", "kind 只能是 daily 或 initial")
    async with pool_of(request).connection() as conn:
        runs = await update_repo.list_runs(conn, kind=kind, limit=max(1, min(limit, 200)))
    return {"runs": [_run_dict(r) for r in runs]}


@router.post("/updates/run", status_code=202)
async def run_update(request: Request) -> dict[str, Any]:
    scheduler = service_of(request, "update_scheduler")
    try:
        run = await scheduler.trigger_manual()
    except ManualTriggerRejected as exc:
        raise error(
            409,
            exc.code.value,
            "无法立即执行每日更新",
            completed_at=exc.completed_at.isoformat() if exc.completed_at else None,
        ) from exc
    return {"run": _run_dict(run)}
