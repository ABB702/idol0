"""最小健康检查与优雅关闭。

- ``GET  /api/health``              ``{"status": "ok", "version": ...}``
- ``POST /api/internal/shutdown``   返回 202 后触发优雅关闭

两个端点同时以无前缀的 ``/health``、``/internal/shutdown`` 暴露（``root_router``），
与设计文档中 Electron 轮询 ``GET /health`` 的写法兼容。所有路径同样需要 Bearer token。

``/health`` 返回 ``{status, db:{ok,host,port,name,user}, pg_jieba:{ok}, log_write_ok, version}``（任务 3.7，不含密码）；
``status`` 恒为 ``ok``（表示后端进程已能响应）；数据库、pg_jieba、日志写入的状态由 ``db.ok`` 等字段给出，
由调用方据此展示（需求 1.8）。
"""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Request

from app.config import VERSION
from app.db.pool import conn_info_from_config
from app.logging_setup import is_log_write_ok


def build_router(*, include_in_schema: bool = True) -> APIRouter:
    r = APIRouter(tags=["health"], include_in_schema=include_in_schema)

    @r.get("/health")
    async def health(request: Request) -> dict:
        container = getattr(request.app.state, "services", None)
        if container is not None:
            return await container.health()
        # 服务容器尚未建立（lifespan 未运行）：只报告配置中的脱敏连接信息
        info = conn_info_from_config(request.app.state.config)
        return {
            "status": "ok",
            "db": {"ok": False, **(info.to_dict() if info else {"host": None, "port": None, "name": None, "user": None})},
            "pg_jieba": {"ok": False},
            "log_write_ok": is_log_write_ok(),
            "version": VERSION,
        }

    @r.post("/internal/shutdown", status_code=202)
    async def shutdown(request: Request, background: BackgroundTasks) -> dict:
        # 响应发出之后再触发关闭，保证调用方能收到 202
        background.add_task(request.app.state.request_shutdown)
        return {"status": "shutting_down"}

    return r


router = build_router()
root_router = build_router(include_in_schema=False)
