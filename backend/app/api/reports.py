"""日报接口（任务 14.6；需求 12.9、16.6–16.9）。

- ``GET  /api/reports``                          报告列表（日期倒序；``kind`` 可选 daily / initial）与未查看数量；
- ``GET  /api/reports/{date}``                   详情（``kind`` 缺省 daily）；
- ``POST /api/reports/{date}/regenerate-summary`` 重新生成摘要与要点（仅每日日报）；
- ``POST /api/reports/{date}/export``            ``{"path": 绝对路径}``，后端把 Markdown 写入该文件；
                                                 写入失败返回 500 与原因，已保存的日报不受影响；
- ``POST /api/reports/{date}/viewed``            清除新日报提醒。
"""

from __future__ import annotations

import asyncio
import os
from datetime import date as date_type
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request

from app.api._deps import container_of, error, pool_of
from app.services import ensure_llm_client
from app.update import report as report_mod
from app.update.report_llm import regenerate_summary

router = APIRouter(tags=["reports"])


def _parse_date(value: str) -> date_type:
    try:
        return date_type.fromisoformat(value)
    except ValueError as exc:
        raise error(422, "invalid_date", "日期格式应为 YYYY-MM-DD") from exc


def _kind(kind: str | None) -> str:
    if kind not in (None, "daily", "initial"):
        raise error(422, "invalid_kind", "kind 只能是 daily 或 initial")
    return kind or report_mod.KIND_DAILY


def _stored_dict(stored: report_mod.StoredReport) -> dict[str, Any]:
    return {
        "id": stored.id,
        "viewed_at": stored.viewed_at.isoformat() if stored.viewed_at else None,
        "created_at": stored.created_at.isoformat(),
        "report": stored.report.to_dict(),
    }


@router.get("/reports")
async def list_reports(request: Request, kind: str | None = None) -> dict[str, Any]:
    if kind not in (None, "daily", "initial"):
        raise error(422, "invalid_kind", "kind 只能是 daily 或 initial")
    async with pool_of(request).connection() as conn:
        items = await report_mod.list_reports(conn, kind=kind)
        unviewed = await report_mod.count_unviewed(conn)
    return {
        "unviewed": unviewed,
        "reports": [
            {
                "id": i.id,
                "kind": i.kind,
                "date": i.report_date.isoformat(),
                "status": i.status,
                "summary_status": i.summary_status,
                "total_docs": i.total_docs,
                "ended_at": i.ended_at.isoformat(),
                "viewed_at": i.viewed_at.isoformat() if i.viewed_at else None,
            }
            for i in items
        ],
    }


@router.get("/reports/{report_date}")
async def get_report(report_date: str, request: Request, kind: str | None = None) -> dict[str, Any]:
    day, k = _parse_date(report_date), _kind(kind)
    async with pool_of(request).connection() as conn:
        stored = await report_mod.get_report(conn, day, k)
    if stored is None:
        raise error(404, "report_not_found", "没有该日期的报告")
    return _stored_dict(stored)


@router.post("/reports/{report_date}/regenerate-summary")
async def regenerate(report_date: str, request: Request) -> dict[str, Any]:
    day = _parse_date(report_date)
    llm = ensure_llm_client(container_of(request))
    pool = pool_of(request)
    async with pool.connection() as conn:
        stored = await report_mod.get_report(conn, day, report_mod.KIND_DAILY)
        if stored is None:
            raise error(404, "report_not_found", "没有该日期的每日日报")
        updated = await regenerate_summary(llm, conn, stored.report)
        saved = await report_mod.update_report_content(conn, updated)
    assert saved is not None
    return _stored_dict(saved)


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


@router.post("/reports/{report_date}/export")
async def export(report_date: str, request: Request, body: dict[str, Any], kind: str | None = None) -> dict[str, Any]:
    day, k = _parse_date(report_date), _kind(kind)
    raw_path = body.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise error(422, "invalid_path", "缺少导出路径")
    path = Path(raw_path)
    if not path.is_absolute():
        raise error(422, "invalid_path", "导出路径必须是绝对路径")
    async with pool_of(request).connection() as conn:
        stored = await report_mod.get_report(conn, day, k)
    if stored is None:
        raise error(404, "report_not_found", "没有该日期的报告")
    text = report_mod.render_report_markdown(stored.report)
    try:
        await asyncio.to_thread(_write_atomic, path, text)
    except OSError as exc:
        raise error(500, "export_failed", f"导出失败：{exc.strerror or type(exc).__name__}") from exc
    return {"path": str(path), "bytes": len(text.encode("utf-8"))}


@router.post("/reports/{report_date}/viewed")
async def viewed(report_date: str, request: Request, kind: str | None = None) -> dict[str, Any]:
    day, k = _parse_date(report_date), _kind(kind)
    async with pool_of(request).connection() as conn:
        found = await report_mod.mark_viewed(conn, day, k)
        unviewed = await report_mod.count_unviewed(conn)
    if not found:
        raise error(404, "report_not_found", "没有该日期的报告")
    return {"unviewed": unviewed}
