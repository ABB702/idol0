"""知识库接口（任务 14.5；需求 5.6、5.9、12.3、12.6、12.10）。

- ``GET  /api/kb/overview``        概览统计（总 Document 数、总 Child_Chunk 数、按主题 / 来源站点统计）；
- ``GET  /api/kb/build``           首次构建状态与进度（至少每 5 秒可读）、站点配置、嵌入模型是否就绪；
- ``PUT  /api/kb/build``           保存首次构建站点配置（``{"sites": {...}}``），逐字段校验，失败 422 且不改动已存配置
                                  （设置保存是全量校验，尚未配置 DeepSeek API Key 时会返回 ``deepseek.api_key`` 必填错误）；
- ``POST /api/kb/build/rebuild``   重新执行首次构建；构建或更新进行中返回 409 ``task_running``。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from app.api._deps import container_of, error, pool_of, service_of
from app.db import kb_repo, queue_repo, update_repo
from app.db.update_repo import RunAlreadyRunning
from app.settings.schema import INITIAL_SITES
from app.update.initial_builder import build_progress_payload

router = APIRouter(tags=["knowledge-base"])


def _run_dict(run: update_repo.UpdateRun) -> dict[str, Any]:
    return {
        "id": run.id,
        "kind": run.kind,
        "trigger": run.trigger,
        "run_date": run.run_date.isoformat(),
        "status": run.status,
        "started_at": run.started_at.isoformat(),
        "ended_at": run.ended_at.isoformat() if run.ended_at else None,
        "failure_reason": run.failure_reason,
        "progress": dict(run.progress),
    }


@router.get("/kb/overview")
async def overview(request: Request) -> dict[str, Any]:
    async with pool_of(request).connection() as conn:
        stats = await kb_repo.overview_stats(conn)
    return {
        "total_documents": stats.total_documents,
        "total_child_chunks": stats.total_child_chunks,
        "by_topic": {t: {"documents": s.documents, "child_chunks": s.child_chunks} for t, s in stats.by_topic.items()},
        "by_site": dict(stats.by_site),
    }


@router.get("/kb/build")
async def build_status(request: Request) -> dict[str, Any]:
    container = container_of(request)
    pool = pool_of(request)
    builder = service_of(request, "initial_builder")
    async with pool.connection() as conn:
        completed_at = await update_repo.get_build_completion(conn)
        runs = await update_repo.list_runs(conn, kind="initial", limit=1)
        run = runs[0] if runs else None
        sites = await queue_repo.list_sites(conn, run.id) if run is not None else []
    settings = await container.settings_store.get()  # type: ignore[union-attr]
    signal = container.get("embedding_signal") if container.has("embedding_signal") else None
    embedding_ready = bool(signal and signal.is_ready())

    if completed_at is not None and not builder.running:
        state = "completed"
    elif run is not None and run.status == "running":
        state = "running" if builder.running else "waiting"
    else:
        state = "not_started"
    return {
        "state": state,  # not_started | waiting（等待嵌入模型 / 其他任务）| running | completed
        "embedding_ready": embedding_ready,
        "completed_at": completed_at.isoformat() if completed_at else None,
        "run": _run_dict(run) if run is not None else None,
        "progress": build_progress_payload(run.id, None, sites) if run is not None else None,
        "config": settings.to_public_dict()["initial_build"],
    }


@router.put("/kb/build")
async def save_build_config(request: Request, body: dict[str, Any]) -> Any:
    from fastapi.responses import JSONResponse

    container = container_of(request)
    store = container.settings_store
    if store is None:
        raise error(503, "db_unavailable", "数据库不可用，无法保存设置")
    settings, errors = await store.save({"initial_build": body})
    if errors:
        return JSONResponse(
            status_code=422,
            content={
                "code": "validation_failed",
                "errors": [{"field": e.field, "code": e.code, "message": e.message} for e in errors],
            },
        )
    return {"config": settings.to_public_dict()["initial_build"], "sites": [s.key for s in INITIAL_SITES]}


@router.post("/kb/build/rebuild", status_code=202)
async def rebuild(request: Request) -> dict[str, Any]:
    builder = service_of(request, "initial_builder")
    try:
        run = await builder.rebuild()
    except RunAlreadyRunning as exc:
        raise error(409, "task_running", "已有构建或更新任务正在执行") from exc
    return {"run_id": run.id}
