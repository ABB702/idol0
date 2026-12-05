"""更新记录仓储：``update_runs`` 的创建、状态流转与查询（需求 13.3、13.5、13.8、21.13）。

所有数据库函数接收一条 ``psycopg.AsyncConnection``，手写 SQL；会产生多条语句或可能违反唯一索引的操作
包在 ``conn.transaction()`` 中（外层已有事务时退化为 SAVEPOINT，因此调用方事务不会被唯一冲突污染）。

状态机（数据库取值为英文，界面显示对应中文）：

- ``running``（执行中）→ ``success`` / ``partial`` / ``failed`` / ``interrupted``；
- 终态不可再变；只有 ``running`` 的记录可以完成、更新进度或被中断。

约束兜底（迁移 0001 的两个部分唯一索引）：

- 同一时刻最多一条 ``running``（首次构建与每日更新合计）→ :class:`RunAlreadyRunning`；
- 同一自然日最多一条 ``success`` / ``partial`` 的每日更新 → :class:`DailyRunAlreadyCompleted`。

约定：

- ``run_date`` 是记录**开始执行时刻**所在的本地自然日（需求 13.3），由调用方按本地时区计算后传入；
- ``interrupted``：应用在执行中被关闭。后端启动时 :func:`interrupt_stale_daily_runs` 把遗留的 ``running``
  每日更新置为 ``interrupted``；遗留的首次构建 ``running`` 不动（由首次构建恢复执行）。
  中断前已入库的 Document 保留（它们的 ``ingest_batch`` 为当日），因此仍计入当日配额；
- 首次构建是否完成以 ``build_completion`` 是否存在为准（:func:`get_build_completion`）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Final, Optional

import psycopg
from psycopg import errors as pg_errors
from psycopg.types.json import Jsonb

__all__ = [
    "DAILY_DONE_STATUSES",
    "DailyRunAlreadyCompleted",
    "KINDS",
    "RunAlreadyRunning",
    "RunNotRunning",
    "STATUSES",
    "TERMINAL_STATUSES",
    "TRIGGERS",
    "UpdateRepoError",
    "UpdateRun",
    "create_run",
    "finish_run",
    "get_build_completion",
    "get_daily_done_run",
    "get_run",
    "get_running_run",
    "interrupt_stale_daily_runs",
    "list_runs",
    "update_progress",
]

KINDS: Final = ("initial", "daily")
TRIGGERS: Final = ("startup", "schedule", "manual", "rebuild")
STATUSES: Final = ("running", "success", "partial", "failed", "interrupted")
TERMINAL_STATUSES: Final = ("success", "partial", "failed", "interrupted")
# 当日"已完成更新"的状态（需求 13.1、13.2、13.9）
DAILY_DONE_STATUSES: Final = ("success", "partial")

_IDX_ONE_RUNNING: Final = "uq_update_runs_one_running"
_IDX_DAILY_DONE: Final = "uq_update_runs_daily_done"


class UpdateRepoError(Exception):
    """更新记录仓储错误基类。"""


class RunAlreadyRunning(UpdateRepoError):
    """已有一条执行中的记录，不能再创建新的 ``running`` 记录。"""

    def __init__(self) -> None:
        super().__init__("已有更新任务正在执行")


class DailyRunAlreadyCompleted(UpdateRepoError):
    """该自然日已存在"成功 / 部分成功"的每日更新记录。"""

    def __init__(self, run_date: date) -> None:
        super().__init__(f"{run_date.isoformat()} 已存在成功或部分成功的每日更新记录")
        self.run_date = run_date


class RunNotRunning(UpdateRepoError):
    """记录不存在或不处于 ``running``，无法完成 / 更新进度。"""

    def __init__(self, run_id: str, status: Optional[str]) -> None:
        detail = "记录不存在" if status is None else f"当前状态为 {status}"
        super().__init__(f"更新记录不在执行中（{run_id}）：{detail}")
        self.run_id = run_id
        self.status = status


@dataclass(frozen=True, slots=True)
class UpdateRun:
    """update_runs 表的一行。"""

    id: str
    kind: str
    trigger: str
    run_date: date
    status: str
    started_at: datetime
    ended_at: Optional[datetime]
    failure_reason: Optional[str]
    progress: Mapping[str, Any]


_COLUMNS: Final = "id::text, kind, trigger, run_date, status, started_at, ended_at, failure_reason, progress"


def _run(row: tuple) -> UpdateRun:
    id_, kind, trigger, run_date, status, started_at, ended_at, failure_reason, progress = row
    return UpdateRun(id_, kind, trigger, run_date, status, started_at, ended_at, failure_reason, progress or {})


def _clean(text: str) -> str:
    # PostgreSQL 的 text 不能存 NUL
    return text.replace("\x00", "\ufffd")


def _clean_json(value: Any) -> Any:
    """递归替换 JSON 字符串中的 NUL（jsonb 无法存储）。"""
    if isinstance(value, str):
        return _clean(value)
    if isinstance(value, Mapping):
        return {_clean(str(k)): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    return value


# --------------------------------------------------------------------------- 创建与流转


async def create_run(
    conn: psycopg.AsyncConnection,
    kind: str,
    trigger: str,
    run_date: date,
    *,
    started_at: Optional[datetime] = None,
    progress: Optional[Mapping[str, Any]] = None,
) -> UpdateRun:
    """创建一条 ``running`` 记录。已有执行中的记录时抛出 :class:`RunAlreadyRunning`。

    ``run_date`` 须为开始执行时刻所在的本地自然日；``started_at`` 缺省取数据库当前时间。
    """
    if kind not in KINDS:
        raise ValueError(f"kind 取值非法：{kind!r}（允许：{list(KINDS)}）")
    if trigger not in TRIGGERS:
        raise ValueError(f"trigger 取值非法：{trigger!r}（允许：{list(TRIGGERS)}）")
    try:
        async with conn.transaction():
            cur = await conn.execute(
                "INSERT INTO update_runs (kind, trigger, run_date, status, started_at, progress)"
                " VALUES (%s, %s, %s, 'running', COALESCE(%s, now()), %s)"
                f" RETURNING {_COLUMNS}",  # type: ignore[arg-type]
                (kind, trigger, run_date, started_at, Jsonb(_clean_json(dict(progress or {})))),
            )
            row = await cur.fetchone()
    except pg_errors.UniqueViolation as exc:
        if exc.diag.constraint_name == _IDX_ONE_RUNNING:
            raise RunAlreadyRunning() from exc
        raise
    assert row is not None
    return _run(row)


async def finish_run(
    conn: psycopg.AsyncConnection,
    run_id: str,
    status: str,
    *,
    failure_reason: Optional[str] = None,
    ended_at: Optional[datetime] = None,
) -> UpdateRun:
    """把 ``running`` 的记录流转到终态并写入结束时间（缺省取数据库当前时间）。

    - 记录不存在或不处于 ``running`` → :class:`RunNotRunning`；
    - 每日更新流转到 ``success`` / ``partial`` 但当日已有这样的记录 → :class:`DailyRunAlreadyCompleted`；
    - ``failed`` 必须给出非空失败原因（需求 13.7 的失败通知要展示原因）；其余状态忽略 ``failure_reason``。
    """
    if status not in TERMINAL_STATUSES:
        raise ValueError(f"终态取值非法：{status!r}（允许：{list(TERMINAL_STATUSES)}）")
    reason: Optional[str] = None
    if status == "failed":
        reason = _clean((failure_reason or "").strip())
        if not reason:
            raise ValueError("状态为 failed 时必须给出失败原因")
    try:
        async with conn.transaction():
            cur = await conn.execute(
                "UPDATE update_runs SET status = %s, ended_at = COALESCE(%s, now()), failure_reason = %s"
                f" WHERE id = %s::uuid AND status = 'running' RETURNING {_COLUMNS}",  # type: ignore[arg-type]
                (status, ended_at, reason, run_id),
            )
            row = await cur.fetchone()
            if row is None:
                existing = await get_run(conn, run_id)
                raise RunNotRunning(run_id, existing.status if existing else None)
    except pg_errors.UniqueViolation as exc:
        if exc.diag.constraint_name == _IDX_DAILY_DONE:
            current = await get_run(conn, run_id)
            raise DailyRunAlreadyCompleted(current.run_date if current else date.min) from exc
        raise
    return _run(row)


async def update_progress(
    conn: psycopg.AsyncConnection, run_id: str, progress: Mapping[str, Any]
) -> UpdateRun:
    """把 ``progress`` 浅合并进 ``running`` 记录的进度（同名键覆盖）。非执行中 → :class:`RunNotRunning`。"""
    cur = await conn.execute(
        "UPDATE update_runs SET progress = progress || %s"
        f" WHERE id = %s::uuid AND status = 'running' RETURNING {_COLUMNS}",  # type: ignore[arg-type]
        (Jsonb(_clean_json(dict(progress))), run_id),
    )
    row = await cur.fetchone()
    if row is None:
        existing = await get_run(conn, run_id)
        raise RunNotRunning(run_id, existing.status if existing else None)
    return _run(row)


async def interrupt_stale_daily_runs(
    conn: psycopg.AsyncConnection, *, ended_at: Optional[datetime] = None
) -> list[UpdateRun]:
    """后端启动时调用：把遗留的 ``running`` 每日更新置为 ``interrupted``（需求 13.3、13.8）。

    首次构建的 ``running`` 记录保持不变（由 Initial_Builder 恢复）。返回被中断的记录。
    """
    cur = await conn.execute(
        "UPDATE update_runs SET status = 'interrupted', ended_at = COALESCE(%s, now())"
        f" WHERE kind = 'daily' AND status = 'running' RETURNING {_COLUMNS}",  # type: ignore[arg-type]
        (ended_at,),
    )
    return [_run(row) for row in await cur.fetchall()]


# --------------------------------------------------------------------------- 查询


async def get_run(conn: psycopg.AsyncConnection, run_id: str) -> Optional[UpdateRun]:
    cur = await conn.execute(
        f"SELECT {_COLUMNS} FROM update_runs WHERE id = %s::uuid",  # type: ignore[arg-type]
        (run_id,),
    )
    row = await cur.fetchone()
    return _run(row) if row else None


async def get_running_run(conn: psycopg.AsyncConnection, kind: Optional[str] = None) -> Optional[UpdateRun]:
    """当前执行中的记录（至多一条）；``kind`` 非空时仅在该类型执行中才返回。"""
    cur = await conn.execute(
        f"SELECT {_COLUMNS} FROM update_runs WHERE status = 'running' AND (%s::text IS NULL OR kind = %s)",  # type: ignore[arg-type]
        (kind, kind),
    )
    row = await cur.fetchone()
    return _run(row) if row else None


async def get_daily_done_run(conn: psycopg.AsyncConnection, run_date: date) -> Optional[UpdateRun]:
    """某自然日"成功 / 部分成功"的每日更新记录（至多一条）；其 ``ended_at`` 即完成时间。"""
    cur = await conn.execute(
        f"SELECT {_COLUMNS} FROM update_runs"  # type: ignore[arg-type]
        " WHERE kind = 'daily' AND run_date = %s AND status IN ('success', 'partial')",
        (run_date,),
    )
    row = await cur.fetchone()
    return _run(row) if row else None


async def list_runs(
    conn: psycopg.AsyncConnection,
    *,
    kind: Optional[str] = None,
    run_date: Optional[date] = None,
    status: Optional[str] = None,
    limit: int = 100,
) -> list[UpdateRun]:
    """按开始时间倒序列出记录，可按类型 / 自然日 / 状态过滤。"""
    cur = await conn.execute(
        f"SELECT {_COLUMNS} FROM update_runs"  # type: ignore[arg-type]
        " WHERE (%s::text IS NULL OR kind = %s)"
        "   AND (%s::date IS NULL OR run_date = %s)"
        "   AND (%s::text IS NULL OR status = %s)"
        " ORDER BY started_at DESC, id LIMIT %s",
        (kind, kind, run_date, run_date, status, status, limit),
    )
    return [_run(row) for row in await cur.fetchall()]


async def get_build_completion(conn: psycopg.AsyncConnection) -> Optional[datetime]:
    """首次构建完成时间；不存在完成记录时为 ``None``（需求 12.9、13.1）。"""
    cur = await conn.execute("SELECT completed_at FROM build_completion WHERE id = 1")
    row = await cur.fetchone()
    return row[0] if row else None
