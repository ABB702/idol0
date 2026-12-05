"""日志目录接口（任务 14.1；需求 20.7）：``GET /api/logs/dir`` 返回日志目录的绝对路径，供 Electron 打开。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from app.logging_setup import get_log_dir, is_log_write_ok
from app.services import LOG_SUBDIR

router = APIRouter(tags=["logs"])


@router.get("/logs/dir")
async def log_dir(request: Request) -> dict[str, Any]:
    directory = get_log_dir() or (request.app.state.config.data_dir / LOG_SUBDIR)
    return {"path": str(directory), "log_write_ok": is_log_write_ok()}
