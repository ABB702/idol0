"""评测仓储与统计（需求 17.9、17.12、18.4、18.8）。

所有数据库函数接收一条 ``psycopg.AsyncConnection``，手写 SQL；多语句操作包在 ``conn.transaction()`` 中
（外层已有事务时退化为 SAVEPOINT）。

约定：

- 每条回复至多一条评测记录（``evaluations.message_id`` 唯一）。:func:`create_evaluation` 在记录已存在时
  （"重新评测"）把它整体重置为 ``running``：清空分数 / 理由 / 原始输出 / 完成时间，重试次数因此重新计算。
- 状态流转只允许 ``running → completed`` 或 ``running → failed``，否则抛出 :class:`EvaluationNotRunning`。
- ``completed``：保存 12 个字段（6 个分数 + 6 条理由）与完成时间；``failed``：不保存任何部分字段，
  只保存全部原始输出及每次的失败类别（``attempts``），并记录完成时间（评测已结束，需求 17.9），
  回复消息本身不被改动（需求 18.4）。
- ``attempts`` 以 JSON 数组 ``[{"raw": ..., "failure_category": ...}]`` 存储；失败类别取自
  :class:`app.agents.eval_parse.EvalFailureCategory`。``raw`` 中的 NUL 字符（PostgreSQL ``jsonb`` 无法存储）
  会被替换为 U+FFFD。
- 统计 :func:`compute_stats` 是纯函数：只统计状态为 ``completed`` 且带完成时间的记录；窗口按本地时区的
  自然日计算，**"最近 N 天"= 本地时区今天往前共 N 个自然日（含今天）**，即
  ``[today − (N−1) 天 的本地 00:00, now]``；平均分为算术平均，按"四舍五入（ROUND_HALF_UP）到两位小数"；
  窗口内没有可统计记录时，样本数为 0 且各维度均值为 ``None``（界面显示"暂无数据"）。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, tzinfo
from decimal import Decimal
from fractions import Fraction
from typing import Final, Optional, Protocol

import psycopg
from psycopg.types.json import Jsonb

from app.agents.eval_parse import SCHEMA_FIELDS, SCORE_FIELDS, EvalFailureCategory, EvaluationResult
from app.db.chat_repo import ChatRepoError, MessageNotFound

__all__ = [
    "EvalAttempt",
    "EvalStats",
    "EvalRepoError",
    "EvaluationNotRunning",
    "EvaluationRecord",
    "STATS_WINDOW_DAYS",
    "WindowStats",
    "complete_evaluation",
    "compute_stats",
    "create_evaluation",
    "fail_evaluation",
    "get_evaluation",
    "get_stats",
    "list_evaluations_by_conversation",
    "window_start",
]

STATS_WINDOW_DAYS: Final = (7, 30)
_FAILURE_CATEGORIES: Final = frozenset(c.value for c in EvalFailureCategory)


class EvalRepoError(ChatRepoError):
    """评测仓储错误基类。"""


class EvaluationNotRunning(EvalRepoError):
    """评测记录不存在或不处于 ``running``，无法完成 / 标记失败。"""

    def __init__(self, message_id: str, status: Optional[str]) -> None:
        detail = "记录不存在" if status is None else f"当前状态为 {status}"
        super().__init__(f"评测不在进行中（消息 {message_id}）：{detail}")
        self.message_id = message_id
        self.status = status


@dataclass(frozen=True, slots=True)
class EvalAttempt:
    """一次评测请求的留痕：原始输出与失败类别（成功的那一次 ``failure_category`` 为 ``None``）。"""

    raw: str
    failure_category: Optional[str] = None

    def __post_init__(self) -> None:
        if self.failure_category is not None and self.failure_category not in _FAILURE_CATEGORIES:
            raise ValueError(
                f"failure_category 取值非法：{self.failure_category!r}（允许：{sorted(_FAILURE_CATEGORIES)}）"
            )


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    """evaluations 表的一行。``result`` 仅在 ``status='completed'`` 时非空。"""

    id: str
    message_id: str
    status: str
    query_text: str
    context_text: str
    ground_truth: str
    result: Optional[EvaluationResult]
    attempts: tuple[EvalAttempt, ...]
    completed_at: Optional[datetime]
    created_at: datetime


_COLUMNS = (
    "id::text, message_id::text, status, query_text, context_text, ground_truth, "
    + ", ".join(SCHEMA_FIELDS)
    + ", attempts, completed_at, created_at"
)
_COLUMNS_E = ", ".join(f"e.{c.strip()}" for c in _COLUMNS.split(","))  # 带表别名，供与 messages 联查
_N_RESULT = len(SCHEMA_FIELDS)


def _record(row: tuple) -> EvaluationRecord:
    id_, message_id, status, query_text, context_text, ground_truth = row[:6]
    values = row[6 : 6 + _N_RESULT]
    attempts_json, completed_at, created_at = row[6 + _N_RESULT :]
    result = EvaluationResult(*values) if status == "completed" else None
    attempts = tuple(
        EvalAttempt(raw=a["raw"], failure_category=a.get("failure_category")) for a in (attempts_json or [])
    )
    return EvaluationRecord(
        id=id_,
        message_id=message_id,
        status=status,
        query_text=query_text,
        context_text=context_text,
        ground_truth=ground_truth,
        result=result,
        attempts=attempts,
        completed_at=completed_at,
        created_at=created_at,
    )


def _attempts_json(attempts: Sequence[EvalAttempt]) -> Jsonb:
    return Jsonb(
        [
            {"raw": a.raw.replace("\x00", "\ufffd"), "failure_category": a.failure_category}
            for a in attempts
        ]
    )


# --------------------------------------------------------------------------- 读写


async def create_evaluation(
    conn: psycopg.AsyncConnection,
    message_id: str,
    query_text: str,
    context_text: str = "",
    ground_truth: str = "",
) -> EvaluationRecord:
    """为一条回复创建（或"重新评测"时重置）评测记录，状态 ``running``。

    ``context_text`` 为实际提供的全部 Parent_Chunk 文本（无上下文时为空串）。
    目标不是回复消息时抛出 :class:`MessageNotFound`。
    """
    reset_results = ", ".join(f"{name} = NULL" for name in SCHEMA_FIELDS)
    async with conn.transaction():
        cur = await conn.execute(
            "SELECT 1 FROM messages WHERE id = %s::uuid AND role = 'assistant'", (message_id,)
        )
        if await cur.fetchone() is None:
            raise MessageNotFound(message_id)
        cur = await conn.execute(
            "INSERT INTO evaluations (message_id, status, query_text, context_text, ground_truth, created_at)"  # type: ignore[arg-type]
            " VALUES (%s::uuid, 'running', %s, %s, %s, clock_timestamp())"
            " ON CONFLICT (message_id) DO UPDATE SET status = 'running',"
            " query_text = EXCLUDED.query_text, context_text = EXCLUDED.context_text,"
            f" ground_truth = EXCLUDED.ground_truth, {reset_results},"
            " attempts = '[]'::jsonb, completed_at = NULL, created_at = EXCLUDED.created_at"
            f" RETURNING {_COLUMNS}",
            (message_id, query_text, context_text, ground_truth),
        )
        return _record(await cur.fetchone())  # type: ignore[arg-type]


async def complete_evaluation(
    conn: psycopg.AsyncConnection,
    message_id: str,
    result: EvaluationResult,
    attempts: Sequence[EvalAttempt] = (),
) -> EvaluationRecord:
    """评测成功：写入 12 个字段与完成时间，状态改为 ``completed``。

    ``attempts`` 可选，用于保留此前失败请求与成功那次的原始输出。记录不在 ``running`` 时抛出
    :class:`EvaluationNotRunning`。
    """
    assignments = ", ".join(f"{name} = %s" for name in SCHEMA_FIELDS)
    params = [getattr(result, name) for name in SCHEMA_FIELDS]
    cur = await conn.execute(
        f"UPDATE evaluations SET status = 'completed', {assignments}, attempts = %s,"  # type: ignore[arg-type]
        " completed_at = clock_timestamp()"
        f" WHERE message_id = %s::uuid AND status = 'running' RETURNING {_COLUMNS}",
        (*params, _attempts_json(attempts), message_id),
    )
    row = await cur.fetchone()
    if row is None:
        raise await _not_running(conn, message_id)
    return _record(row)


async def fail_evaluation(
    conn: psycopg.AsyncConnection, message_id: str, attempts: Sequence[EvalAttempt]
) -> EvaluationRecord:
    """评测失败：不保存任何部分字段，保存全部原始输出与各次失败类别，状态改为 ``failed``。

    每个 ``attempt`` 必须带失败类别。记录不在 ``running`` 时抛出 :class:`EvaluationNotRunning`。
    """
    if any(a.failure_category is None for a in attempts):
        raise ValueError("评测失败时每次请求都必须带失败类别")
    cur = await conn.execute(
        "UPDATE evaluations SET status = 'failed', attempts = %s, completed_at = clock_timestamp()"
        f" WHERE message_id = %s::uuid AND status = 'running' RETURNING {_COLUMNS}",  # type: ignore[arg-type]
        (_attempts_json(attempts), message_id),
    )
    row = await cur.fetchone()
    if row is None:
        raise await _not_running(conn, message_id)
    return _record(row)


async def _not_running(conn: psycopg.AsyncConnection, message_id: str) -> EvaluationNotRunning:
    cur = await conn.execute("SELECT status FROM evaluations WHERE message_id = %s::uuid", (message_id,))
    row = await cur.fetchone()
    return EvaluationNotRunning(message_id, row[0] if row else None)


async def get_evaluation(conn: psycopg.AsyncConnection, message_id: str) -> Optional[EvaluationRecord]:
    """某条回复的评测记录；没有则返回 ``None``（即"未评测"）。"""
    cur = await conn.execute(
        f"SELECT {_COLUMNS} FROM evaluations WHERE message_id = %s::uuid",  # type: ignore[arg-type]
        (message_id,),
    )
    row = await cur.fetchone()
    return _record(row) if row else None


async def list_evaluations_by_conversation(
    conn: psycopg.AsyncConnection, conversation_id: str
) -> dict[str, EvaluationRecord]:
    """会话内全部评测记录（``message_id -> 记录``），供消息列表一次取回；未评测的消息不出现。"""
    cur = await conn.execute(
        f"SELECT {_COLUMNS_E} FROM evaluations e JOIN messages m ON m.id = e.message_id"  # type: ignore[arg-type]
        " WHERE m.conversation_id = %s::uuid ORDER BY m.seq",
        (conversation_id,),
    )
    return {rec.message_id: rec for rec in map(_record, await cur.fetchall())}


# --------------------------------------------------------------------------- 统计


class _StatsSample(Protocol):
    """compute_stats 需要的最小字段集合；:class:`EvaluationRecord` 满足它。"""

    status: str
    completed_at: Optional[datetime]
    result: Optional[EvaluationResult]


@dataclass(frozen=True, slots=True)
class WindowStats:
    """一个时间窗口的统计。``averages`` 的值为两位小数 ``Decimal``；``count == 0`` 时全部为 ``None``（"暂无数据"）。"""

    days: int
    count: int
    averages: Mapping[str, Optional[Decimal]]

    @property
    def has_data(self) -> bool:
        return self.count > 0


@dataclass(frozen=True, slots=True)
class EvalStats:
    last_7_days: WindowStats
    last_30_days: WindowStats


def window_start(now: datetime, tz: tzinfo, days: int) -> datetime:
    """"最近 ``days`` 天"窗口的起点：本地时区今天往前 ``days − 1`` 天的 00:00（时区感知）。"""
    if days < 1:
        raise ValueError("days 必须 ≥ 1")
    if now.tzinfo is None:
        raise ValueError("now 必须带时区")
    first_day: date = now.astimezone(tz).date() - timedelta(days=days - 1)
    return datetime.combine(first_day, time.min, tzinfo=tz)


_TWO_PLACES = Decimal("0.01")


def _mean_2dp(values: Sequence[Decimal]) -> Decimal:
    """精确算术平均并四舍五入（ROUND_HALF_UP）到两位小数；用 Fraction 避免任何中间舍入。"""
    mean = sum((Fraction(v) for v in values), Fraction(0)) / len(values)
    cents = (mean * 100 + Fraction(1, 2)).__floor__()
    return (Decimal(cents) / 100).quantize(_TWO_PLACES)


def _window_stats(samples: Sequence[EvaluationResult], days: int) -> WindowStats:
    if not samples:
        return WindowStats(days=days, count=0, averages={name: None for name in SCORE_FIELDS})
    return WindowStats(
        days=days,
        count=len(samples),
        averages={name: _mean_2dp([Decimal(getattr(r, name)) for r in samples]) for name in SCORE_FIELDS},
    )


def compute_stats(records: Iterable[_StatsSample], now: datetime, tz: tzinfo) -> EvalStats:
    """最近 7 天与 30 天的各维度平均分与样本数（需求 17.12、18.8）。

    只统计 ``status == 'completed'`` 且 ``completed_at`` 落在 ``[window_start, now]`` 内的记录
    （评测失败、评测中与完成时间在 ``now`` 之后的记录不计入）。``now`` 与 ``completed_at`` 必须带时区。
    """
    if now.tzinfo is None:
        raise ValueError("now 必须带时区")
    starts = {days: window_start(now, tz, days) for days in STATS_WINDOW_DAYS}
    buckets: dict[int, list[EvaluationResult]] = {days: [] for days in STATS_WINDOW_DAYS}
    for rec in records:
        if rec.status != "completed" or rec.completed_at is None or rec.result is None:
            continue
        if rec.completed_at.tzinfo is None:
            raise ValueError("completed_at 必须带时区")
        if rec.completed_at > now:
            continue
        for days, start in starts.items():
            if rec.completed_at >= start:
                buckets[days].append(rec.result)
    return EvalStats(
        last_7_days=_window_stats(buckets[7], 7),
        last_30_days=_window_stats(buckets[30], 30),
    )


async def get_stats(conn: psycopg.AsyncConnection, now: datetime, tz: tzinfo) -> EvalStats:
    """查询 30 天窗口内已完成的评测并交给 :func:`compute_stats`（失败 / 评测中的记录在 SQL 中即被排除）。"""
    start = window_start(now, tz, max(STATS_WINDOW_DAYS))
    cur = await conn.execute(
        f"SELECT {_COLUMNS} FROM evaluations"  # type: ignore[arg-type]
        " WHERE status = 'completed' AND completed_at >= %s AND completed_at <= %s",
        (start, now),
    )
    return compute_stats([_record(row) for row in await cur.fetchall()], now, tz)
