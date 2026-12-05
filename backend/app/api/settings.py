"""设置接口（任务 14.1；需求 2.1、2.3–2.8、2.11、2.12）。

- ``GET  /api/settings``          当前设置；API Key 仅返回掩码（需求 2.5、2.12）；
- ``PUT  /api/settings``          全量校验后保存；失败返回 422 与逐字段错误，已存配置不变；
                                  成功后新配置对此后所有模型调用立即生效（LLM_Client 每次调用读取最新设置，需求 2.11）；
- ``POST /api/settings/llm/test`` 测试连接，15 秒内返回；请求体可带设置页当前输入的 ``api_key`` / ``base_url`` / ``model``
                                  （``api_key`` 等于掩码显示值时使用已存 Key，需求 2.6）。
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from app.redact import set_known_api_keys
from app.services import ServiceContainer, ensure_llm_client
from app.settings.secrets import SecretStoreError, resolve_submitted_key
from app.settings.store import SettingsStore

logger = logging.getLogger(__name__)

router = APIRouter(tags=["settings"])


def _store(request: Request) -> SettingsStore:
    container: ServiceContainer | None = getattr(request.app.state, "services", None)
    store = container.settings_store if container is not None else None
    if store is None:
        raise HTTPException(status_code=503, detail={"code": "db_unavailable", "message": "数据库不可用，无法读写设置"})
    return store


@router.get("/settings")
async def get_settings(request: Request) -> dict[str, Any]:
    store = _store(request)
    settings = await store.get()
    return settings.to_public_dict()


@router.put("/settings")
async def put_settings(request: Request, body: dict[str, Any]) -> Any:
    store = _store(request)
    try:
        settings, errors = await store.save(body)
    except SecretStoreError as exc:
        raise HTTPException(status_code=500, detail={"code": "secret_store_failed", "message": str(exc)}) from exc
    except Exception as exc:  # noqa: BLE001 - 数据库 / 凭据管理器写入失败；已存配置未改动
        logger.error("保存设置失败：%s", type(exc).__name__)
        raise HTTPException(
            status_code=500, detail={"code": "save_failed", "message": f"保存设置失败：{type(exc).__name__}"}
        ) from exc
    if errors:
        return JSONResponse(
            status_code=422,
            content={
                "code": "validation_failed",
                "errors": [{"field": e.field, "code": e.code, "message": e.message} for e in errors],
            },
        )
    set_known_api_keys([settings.deepseek.api_key])
    return settings.to_public_dict()


@router.post("/settings/llm/test")
async def test_llm_connection(request: Request, body: dict[str, Any] | None = None) -> dict[str, Any]:
    store = _store(request)
    container: ServiceContainer = request.app.state.services
    current = (await store.get()).deepseek
    body = body or {}

    def pick(name: str, stored: str) -> str:
        value = body.get(name)
        return value if isinstance(value, str) and value != "" else stored

    submitted_key = body.get("api_key")
    api_key = (
        resolve_submitted_key(submitted_key, current.api_key)
        if isinstance(submitted_key, str) and submitted_key != ""
        else current.api_key
    )
    llm = ensure_llm_client(container)
    result = await llm.test_connection(
        api_key=api_key,
        base_url=pick("base_url", current.base_url),
        model=pick("model", current.model),
    )
    return result.to_dict()


__all__ = ["router"]
