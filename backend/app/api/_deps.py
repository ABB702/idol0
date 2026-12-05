"""API 路由共用的依赖获取与错误辅助（以下划线开头，不会被当作路由模块挂载）。"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException, Request

from app.services import ServiceContainer

__all__ = ["container_of", "pool_of", "service_of", "error"]


def error(status: int, code: str, message: str, **extra: Any) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message, **extra})


def container_of(request: Request) -> ServiceContainer:
    container: ServiceContainer | None = getattr(request.app.state, "services", None)
    if container is None:
        raise error(503, "service_unavailable", "后端服务尚未就绪")
    return container


def pool_of(request: Request) -> Any:
    container = container_of(request)
    if container.pool is None:
        raise error(503, "db_unavailable", container.db_error or "数据库不可用")
    return container.pool


def service_of(request: Request, name: str) -> Any:
    container = container_of(request)
    if not container.has(name):
        reason = container.wiring_errors.get(f"app.wiring.{name}") or f"服务未就绪：{name}"
        raise error(503, "service_unavailable", reason)
    return container.get(name)
