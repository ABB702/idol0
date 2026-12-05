"""本地模型接口（任务 14.2；需求 2.2、2.13、2.14、21.2、21.4、21.17）。

``key`` 限定为 ``bge-m3`` 与 ``bge-reranker-v2-m3``，其余返回 404。

- ``GET  /api/models``                    两个模型的状态快照；
- ``POST /api/models/{key}/download``     下载（可带 ``{"source": ...}``，缺省 ModelScope）；
- ``POST /api/models/{key}/pause``        暂停下载；
- ``POST /api/models/{key}/resume``       继续 / 重试（仅"下载已暂停"有效）；
- ``POST /api/models/{key}/redownload``   重新下载（仅"文件损坏"有效）；
- ``POST /api/models/{key}/reload``       重试加载（仅"加载失败"或"已下载未加载"有效）；
- ``POST /api/models/{key}/selftest``     测试加载 / 推理，120 秒内返回成功或失败原因类别。

请求被接受返回 202，被忽略（重复请求或当前状态不允许）返回 409 与当前状态，状态快照随响应返回。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.api._deps import error, service_of
from app.models.manifest import DownloadSource
from app.models.model_manager import MODEL_ORDER, ModelManager

router = APIRouter(tags=["models"])

_SOURCE_ALIASES: dict[str, DownloadSource] = {
    "modelscope": DownloadSource.MODELSCOPE,
    "hf-mirror": DownloadSource.HF_MIRROR,
    "hf_mirror": DownloadSource.HF_MIRROR,
    "huggingface": DownloadSource.HUGGINGFACE,
    **{s.value.lower(): s for s in DownloadSource},
}


def _manager(request: Request) -> ModelManager:
    return service_of(request, "model_manager")


def _key(key: str) -> str:
    if key not in MODEL_ORDER:
        raise error(404, "unknown_model", f"未知模型：{key}")
    return key


def _source(body: dict[str, Any] | None) -> DownloadSource | None:
    raw = (body or {}).get("source")
    if raw is None or raw == "":
        return None
    source = _SOURCE_ALIASES.get(str(raw).strip().lower())
    if source is None:
        raise error(422, "invalid_source", f"不支持的下载源：{raw}", allowed=[s.value for s in DownloadSource])
    return source


def _result(manager: ModelManager, key: str, accepted: bool) -> JSONResponse:
    return JSONResponse(
        status_code=202 if accepted else 409,
        content={"accepted": accepted, "model": manager.status_dict(key)},
    )


@router.get("/models")
async def list_models(request: Request) -> dict[str, Any]:
    return {"models": _manager(request).statuses()}


@router.post("/models/{key}/download")
async def download(key: str, request: Request, body: dict[str, Any] | None = None) -> JSONResponse:
    manager = _manager(request)
    result = manager.download(_source(body), [_key(key)])
    return _result(manager, key, key in result.accepted)


@router.post("/models/{key}/pause")
async def pause(key: str, request: Request) -> JSONResponse:
    manager = _manager(request)
    return _result(manager, key, await manager.pause(_key(key)))


@router.post("/models/{key}/resume")
async def resume(key: str, request: Request, body: dict[str, Any] | None = None) -> JSONResponse:
    manager = _manager(request)
    result = manager.resume(_key(key), _source(body))
    return _result(manager, key, key in result.accepted)


@router.post("/models/{key}/redownload")
async def redownload(key: str, request: Request, body: dict[str, Any] | None = None) -> JSONResponse:
    manager = _manager(request)
    result = manager.redownload(_key(key), _source(body))
    return _result(manager, key, key in result.accepted)


@router.post("/models/{key}/reload")
async def reload(key: str, request: Request) -> JSONResponse:
    manager = _manager(request)
    return _result(manager, key, manager.retry_load(_key(key)))


@router.post("/models/{key}/selftest")
async def selftest(key: str, request: Request) -> dict[str, Any]:
    manager = _manager(request)
    result = await manager.self_test(_key(key))
    return result.to_dict()
