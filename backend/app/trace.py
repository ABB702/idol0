"""执行轨迹记录器（需求 19.3）。

每次对话请求、知识库更新（首次构建 / 每日更新）或评测对应一条 ``execution_traces``，其下每个
Agent / 步骤一行 ``trace_steps``：名称、开始时间、耗时（毫秒）、状态（成功 / 失败 / 跳过）、
失败信息（仅失败时）与 detail（JSON）。

设计要点：
- **逐步落库**：每个步骤结束时立即写入并提交，检索整体超时被取消时，已完成步骤的记录不会丢失；
  被取消的步骤本身记为"失败"（错误信息 ``cancelled``）。
- **记录失败不影响业务**：数据库写入异常只记 WARN 日志，不向调用方抛出；步骤内部抛出的业务异常
  原样向上传播（记录后重新抛出）。
- **脱敏**：失败信息与 detail 中的字符串经 :func:`app.redact.redact_text` 处理，API Key 不落库。
- **传递方式**：优先随 LangGraph ``config["configurable"]["trace"]`` 传入（见 :func:`get_recorder`），
  也可用 :func:`use_trace` 设置 ``contextvars``，供不经过 ``config`` 的辅助函数使用。
- **保留**：:func:`purge_older_than` 复用日志清理的日期规则（保留含当日在内最近 14 个自然日）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date, datetime, time as dt_time
from typing import Any, Literal

from psycopg.types.json import Jsonb

from app.logging_setup import LOG_RETENTION_DAYS, local_now, retention_cutoff
from app.redact import redact_text

logger = logging.getLogger(__name__)

TraceKind = Literal["chat", "initial", "daily", "eval"]
StepStatus = Literal["success", "failed", "skipped"]

TRACE_KINDS: tuple[str, ...] = ("chat", "initial", "daily", "eval")
STEP_STATUSES: tuple[str, ...] = ("success", "failed", "skipped")

# 失败信息的最大长度（字符），防止异常文本过长撑大轨迹
MAX_ERROR_LENGTH = 1000
CANCELLED_ERROR = "cancelled"

CONFIGURABLE_KEY = "trace"


def _json_default(value: Any) -> Any:
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    return str(value)


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=_json_default)


def redact_value(value: Any) -> Any:
    """递归脱敏：字符串经 ``redact_text``，容器逐项处理；其余类型原样返回。"""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, Mapping):
        return {redact_text(str(k)): redact_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [redact_value(v) for v in value]
    return value


def describe_error(exc: BaseException) -> str:
    """异常的简短、已脱敏、长度受限的描述。"""
    text = str(exc).strip()
    message = f"{type(exc).__name__}: {text}" if text else type(exc).__name__
    message = redact_text(message)
    if len(message) > MAX_ERROR_LENGTH:
        message = message[: MAX_ERROR_LENGTH - 1] + "…"
    return message


@dataclass(frozen=True)
class StepRecord:
    """内存中的步骤记录（与 ``trace_steps`` 一行对应）。"""

    idx: int
    name: str
    started_at: datetime
    duration_ms: int
    status: StepStatus
    error: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


class TraceRecorder:
    """一条执行轨迹的记录器。

    ``pool`` 需提供 ``connection()`` 异步上下文管理器（如 ``psycopg_pool.AsyncConnectionPool``），
    退出时提交事务。``pool`` 为 None 时仅在内存中记录（``steps``），用于未启用持久化的场景。
    """

    def __init__(
        self,
        pool: Any | None,
        kind: TraceKind,
        ref_id: uuid.UUID | str,
        *,
        clock: Callable[[], datetime] = local_now,
    ) -> None:
        if kind not in TRACE_KINDS:
            raise ValueError(f"未知的轨迹类型：{kind!r}")
        self._pool = pool
        self.kind: TraceKind = kind
        self.ref_id = uuid.UUID(str(ref_id))
        self._clock = clock
        self.trace_id: uuid.UUID | None = None
        self.steps: list[StepRecord] = []
        self._next_idx = 0
        self._start_lock = asyncio.Lock()

    # ---- 轨迹头 ----
    async def start(self) -> uuid.UUID | None:
        """创建 ``execution_traces`` 行（幂等）。持久化失败返回 None，之后的步骤仅保留在内存中。"""
        if self._pool is None:
            return None
        async with self._start_lock:
            if self.trace_id is not None:
                return self.trace_id
            try:
                async with self._pool.connection() as conn:
                    cur = await conn.execute(
                        "INSERT INTO execution_traces (kind, ref_id) VALUES (%s, %s) RETURNING id",
                        (self.kind, self.ref_id),
                    )
                    row = await cur.fetchone()
                self.trace_id = row[0] if row else None
            except Exception as exc:  # noqa: BLE001 - 记录轨迹失败不得影响业务
                logger.warning("创建执行轨迹失败：%s", describe_error(exc))
                self.trace_id = None
            return self.trace_id

    # ---- 步骤 ----
    def _allocate_idx(self) -> int:
        idx = self._next_idx
        self._next_idx += 1
        return idx

    async def _persist(self, record: StepRecord) -> None:
        if self._pool is None:
            return
        trace_id = self.trace_id or await self.start()
        if trace_id is None:
            return
        try:
            async with self._pool.connection() as conn:
                await conn.execute(
                    "INSERT INTO trace_steps"
                    " (trace_id, idx, name, started_at, duration_ms, status, error, detail)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        trace_id,
                        record.idx,
                        record.name,
                        record.started_at,
                        record.duration_ms,
                        record.status,
                        record.error,
                        Jsonb(record.detail, dumps=_dumps),
                    ),
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("写入执行轨迹步骤 %r 失败：%s", record.name, describe_error(exc))

    async def record(
        self,
        name: str,
        status: StepStatus,
        *,
        started_at: datetime | None = None,
        duration_ms: int = 0,
        error: str | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> StepRecord:
        """直接记录一个已完成的步骤（``error`` 仅在 ``status='failed'`` 时保留）。"""
        if status not in STEP_STATUSES:
            raise ValueError(f"未知的步骤状态：{status!r}")
        record = StepRecord(
            idx=self._allocate_idx(),
            name=name,
            started_at=started_at or self._clock(),
            duration_ms=max(0, int(duration_ms)),
            status=status,
            error=redact_text(error)[:MAX_ERROR_LENGTH] if status == "failed" and error else None,
            detail=redact_value(dict(detail)) if detail else {},
        )
        self.steps.append(record)
        await self._persist(record)
        return record

    async def skip(self, name: str, *, detail: Mapping[str, Any] | None = None) -> StepRecord:
        """记录一个"跳过"的步骤（如直接回答路径的检索步骤），耗时 0。"""
        return await self.record(name, "skipped", detail=detail)

    @asynccontextmanager
    async def step(self, name: str, *, detail: dict[str, Any] | None = None) -> AsyncIterator[dict[str, Any]]:
        """记录一个步骤：正常退出为成功，异常 / 取消为失败（异常原样重新抛出）。

        上下文值是步骤的 detail 字典，可在步骤执行中补充：``async with rec.step("x") as d: d["hits"] = 3``。
        """
        step_detail: dict[str, Any] = dict(detail) if detail else {}
        started_at = self._clock()
        t0 = time.perf_counter()
        status: StepStatus = "success"
        error: str | None = None
        try:
            yield step_detail
        except asyncio.CancelledError:
            status, error = "failed", CANCELLED_ERROR
            raise
        except BaseException as exc:
            status, error = "failed", describe_error(exc)
            raise
        finally:
            duration_ms = int((time.perf_counter() - t0) * 1000)
            # 取消时也要写完这一行：shield 使写入不被同一次取消中断
            writer = asyncio.ensure_future(
                self.record(
                    name,
                    status,
                    started_at=started_at,
                    duration_ms=duration_ms,
                    error=error,
                    detail=step_detail,
                )
            )
            await asyncio.shield(writer)

    # ---- 读取 ----
    def snapshot(self) -> list[StepRecord]:
        """内存中已记录步骤的副本（按 idx 升序）。"""
        return list(self.steps)


# ---------------------------------------------------------------------------
# 传递：config["configurable"] 与 contextvars
# ---------------------------------------------------------------------------

_current: ContextVar[TraceRecorder | None] = ContextVar("idol0_current_trace", default=None)


def current_recorder() -> TraceRecorder | None:
    """当前 contextvars 中的记录器（未设置为 None）。"""
    return _current.get()


@contextmanager
def use_trace(recorder: TraceRecorder | None):
    """在当前上下文中设置记录器，退出时恢复。"""
    token = _current.set(recorder)
    try:
        yield recorder
    finally:
        _current.reset(token)


def trace_config(recorder: TraceRecorder, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """返回带记录器的 LangGraph config：``config["configurable"]["trace"] = recorder``（不修改入参）。"""
    base = dict(config or {})
    configurable = dict(base.get("configurable") or {})
    configurable[CONFIGURABLE_KEY] = recorder
    base["configurable"] = configurable
    return base


def get_recorder(config: Mapping[str, Any] | None = None) -> TraceRecorder:
    """取记录器：先看 ``config["configurable"]["trace"]``，再看 contextvars；都没有则返回仅内存的空记录器。"""
    if config:
        configurable = config.get("configurable") or {}
        found = configurable.get(CONFIGURABLE_KEY)
        if isinstance(found, TraceRecorder):
            return found
    found = _current.get()
    if found is not None:
        return found
    return TraceRecorder(None, "chat", uuid.uuid4())


# ---------------------------------------------------------------------------
# 查询与清理
# ---------------------------------------------------------------------------


async def fetch_trace(pool: Any, ref_id: uuid.UUID | str, kind: TraceKind | None = None) -> dict[str, Any] | None:
    """按 ``ref_id``（可选 ``kind``）取最新一条轨迹及其步骤（按 idx 升序）；不存在返回 None。"""
    where, params = "ref_id = %s", [uuid.UUID(str(ref_id))]
    if kind is not None:
        where += " AND kind = %s"
        params.append(kind)
    async with pool.connection() as conn:
        cur = await conn.execute(
            f"SELECT id, kind, ref_id, created_at FROM execution_traces WHERE {where}"  # noqa: S608 - where 为固定片段
            " ORDER BY created_at DESC, id LIMIT 1",
            params,
        )
        head = await cur.fetchone()
        if head is None:
            return None
        cur = await conn.execute(
            "SELECT idx, name, started_at, duration_ms, status, error, detail"
            " FROM trace_steps WHERE trace_id = %s ORDER BY idx",
            (head[0],),
        )
        rows = await cur.fetchall()
    return {
        "id": head[0],
        "kind": head[1],
        "ref_id": head[2],
        "created_at": head[3],
        "steps": [
            {
                "idx": r[0],
                "name": r[1],
                "started_at": r[2],
                "duration_ms": r[3],
                "status": r[4],
                "error": r[5],
                "detail": r[6],
            }
            for r in rows
        ],
    }


def purge_cutoff(today: date, days: int = LOG_RETENTION_DAYS) -> datetime:
    """清理分界时刻：保留窗口最早一天（``retention_cutoff``）的本地 00:00；``created_at`` 早于它的轨迹应删除。"""
    return datetime.combine(retention_cutoff(today, days), dt_time.min).astimezone()


async def purge_older_than(
    pool: Any,
    days: int = LOG_RETENTION_DAYS,
    *,
    today: date | None = None,
    clock: Callable[[], datetime] = local_now,
) -> int:
    """删除超出保留期的执行轨迹（``trace_steps`` 经级联删除），返回删除的轨迹条数。

    日期规则与日志清理一致：保留含当日在内最近 ``days``（默认 14）个自然日（本地时区），
    即 ``created_at`` 的本地日期早于 ``today − (days − 1)`` 的轨迹被删除。
    """
    today = today or clock().date()
    cutoff = purge_cutoff(today, days)
    async with pool.connection() as conn:
        cur = await conn.execute("DELETE FROM execution_traces WHERE created_at < %s", (cutoff,))
        return cur.rowcount


# 与设计文档的用法对齐：``TraceRecorder.purge_older_than(pool, 14)``
TraceRecorder.purge_older_than = staticmethod(purge_older_than)  # type: ignore[attr-defined]
