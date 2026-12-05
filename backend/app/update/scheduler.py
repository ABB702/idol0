"""Update_Scheduler：每日更新的触发判定与后台循环（需求 13.1–13.7、13.9、13.10、21.13）。

分两层：

1. **纯函数**（可用假时钟做状态机测试）

   - :func:`decide`：自动触发（启动检测 / 设定时间检测）。输入 :class:`Snapshot`，输出 :class:`Decision`
     （是否触发、触发来源、新的标志值与原因）。规则（按顺序）：

     a. 自然日切换时重置 ``schedule_check_pending``；当日本地时间首次到达设定时间时置位
        ``schedule_check_pending``（每个自然日只置位一次，用 ``schedule_armed_date`` 记录）；
     b. 没有待处理标志 → 不触发；
     c. 当日已有"成功 / 部分成功"记录 → 清除标志，不触发（需求 13.1、13.2）；
     d. 首次构建未完成且没有构建在执行 → 清除标志（需求 13.1）；
     e. 有任务执行中（含首次构建）或嵌入模型未就绪 → **保留**标志，等下一次 tick（需求 13.5、13.6、21.13）；
     f. 否则触发并清除标志。

     失败的当日更新不产生"已完成"，所以不会让标志被清除以外的任何副作用；它也不会自动重试：
     标志在触发时已清除，只有下一次启动检测或设定时间检测才会重新判断（需求 13.7）。
     间隔多日启动只触发当日一次，错过的日期不补（需求 13.4），因为触发只携带当日 ``run_date``。

   - :func:`decide_manual`：手动触发（需求 13.9、13.10），不满足条件时给出 409 原因码，优先级
     ``task_running`` > ``already_done_today`` > ``initial_not_done`` > ``embedding_not_ready``。

2. :class:`UpdateScheduler`：30 秒一次 tick 的 ``asyncio`` 后台循环（满足 60 秒内检测），从数据库读取快照，
   调用 :func:`decide`，触发时创建 ``running`` 的 ``update_runs`` 记录并在后台任务中执行 ``run_daily`` 回调。
   手动触发 :meth:`UpdateScheduler.trigger_manual` 直接评估，不等 tick（5 秒内触发，需求 13.9）。
   数据库的"同一时刻最多一条 running"索引是并发兜底。

时间一律使用本地时区：``clock()`` 返回本地时间（缺省 ``datetime.now().astimezone()``），
``run_date`` 取 ``clock().date()``，即记录开始执行时刻所在的自然日（需求 13.3）。
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, replace
from datetime import date, datetime, time
from enum import Enum
from typing import Final, Optional

import psycopg

from app.db import update_repo
from app.db.update_repo import UpdateRun

__all__ = [
    "DEFAULT_SCHEDULE_TIME",
    "Decision",
    "DecisionReason",
    "ManualDecision",
    "ManualRejection",
    "ManualTriggerRejected",
    "Snapshot",
    "TICK_SECONDS",
    "TriggerSource",
    "UpdateScheduler",
    "decide",
    "decide_manual",
    "parse_schedule_time",
]

_log = logging.getLogger(__name__)

TICK_SECONDS: Final = 30.0
DEFAULT_SCHEDULE_TIME: Final = time(9, 0)
_SCHEDULE_TIME_RE: Final = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def parse_schedule_time(value: str) -> time:
    """解析 ``HH:MM`` 设定时间（00:00–23:59）；格式不合法抛出 ``ValueError``。"""
    match = _SCHEDULE_TIME_RE.match(value.strip())
    if match is None:
        raise ValueError(f"设定时间必须是 HH:MM 格式（00:00 至 23:59）：{value!r}")
    return time(int(match.group(1)), int(match.group(2)))


class TriggerSource(str, Enum):
    """自动触发的来源，对应 ``update_runs.trigger``。"""

    STARTUP = "startup"
    SCHEDULE = "schedule"


class DecisionReason(str, Enum):
    """:func:`decide` 的原因，便于日志与测试断言。"""

    NO_PENDING = "no_pending"  # 没有待处理的检测标志
    ALREADY_DONE_TODAY = "already_done_today"  # 当日已有成功 / 部分成功 → 清除标志
    INITIAL_NOT_DONE = "initial_not_done"  # 首次构建未完成且无构建执行中 → 清除标志
    DEFERRED_TASK_RUNNING = "deferred_task_running"  # 有任务执行中 → 保留标志
    DEFERRED_EMBEDDING_NOT_READY = "deferred_embedding_not_ready"  # 嵌入模型未就绪 → 保留标志
    TRIGGERED = "triggered"  # 触发当日更新并清除标志


@dataclass(frozen=True, slots=True)
class Snapshot:
    """一次判定的输入快照。

    - ``now``：当前本地时间（决定自然日与是否到达设定时间）；
    - ``initial_done``：存在首次构建完成记录；``initial_running``：首次构建执行中；
    - ``task_running``：有任何更新 / 首次构建在执行（首次构建执行中时也视为 True）；
    - ``embedding_ready``：嵌入模型状态为"已就绪"；
    - ``daily_done_today`` / ``daily_done_at``：当日是否存在成功 / 部分成功记录及其完成时间；
    - ``schedule_time``：每日设定时间；
    - ``startup_check_pending`` / ``schedule_check_pending``：待处理的检测标志；
    - ``schedule_armed_date``：设定时间检测标志最近一次置位所属的自然日。
    """

    now: datetime
    initial_done: bool
    initial_running: bool
    task_running: bool
    embedding_ready: bool
    daily_done_today: bool
    schedule_time: time = DEFAULT_SCHEDULE_TIME
    startup_check_pending: bool = False
    schedule_check_pending: bool = False
    schedule_armed_date: Optional[date] = None
    daily_done_at: Optional[datetime] = None

    @property
    def today(self) -> date:
        return self.now.date()


@dataclass(frozen=True, slots=True)
class Decision:
    """:func:`decide` 的输出：是否触发，以及判定后的标志状态（调用方应保存下来用于下一次 tick）。"""

    trigger: Optional[TriggerSource]
    startup_check_pending: bool
    schedule_check_pending: bool
    schedule_armed_date: Optional[date]
    reason: DecisionReason

    @property
    def should_trigger(self) -> bool:
        return self.trigger is not None


def decide(snapshot: Snapshot) -> Decision:
    """自动触发判定（纯函数）。规则见模块文档。"""
    s = snapshot
    startup = s.startup_check_pending
    schedule = s.schedule_check_pending
    armed = s.schedule_armed_date

    # a. 自然日切换重置设定时间标志；当日首次到达设定时间则置位（每个自然日只置位一次）
    if armed != s.today:
        schedule = False
        if s.now.time() >= s.schedule_time:
            schedule = True
            armed = s.today

    def result(
        trigger: Optional[TriggerSource], reason: DecisionReason, *, keep: bool
    ) -> Decision:
        return Decision(
            trigger,
            startup and keep,
            schedule and keep,
            armed,
            reason,
        )

    # b. 无待处理标志
    if not (startup or schedule):
        return result(None, DecisionReason.NO_PENDING, keep=True)
    # c. 当日已有成功 / 部分成功
    if s.daily_done_today:
        return result(None, DecisionReason.ALREADY_DONE_TODAY, keep=False)
    # d. 首次构建未完成且无构建在执行
    if not s.initial_done and not s.initial_running:
        return result(None, DecisionReason.INITIAL_NOT_DONE, keep=False)
    # e. 任务执行中 / 嵌入模型未就绪：保留标志
    if s.task_running or s.initial_running:
        return result(None, DecisionReason.DEFERRED_TASK_RUNNING, keep=True)
    if not s.embedding_ready:
        return result(None, DecisionReason.DEFERRED_EMBEDDING_NOT_READY, keep=True)
    # f. 触发
    source = TriggerSource.STARTUP if startup else TriggerSource.SCHEDULE
    return result(source, DecisionReason.TRIGGERED, keep=False)


class ManualRejection(str, Enum):
    """手动触发被拒绝的 409 原因码（需求 13.5、13.10）。"""

    ALREADY_DONE_TODAY = "already_done_today"
    INITIAL_NOT_DONE = "initial_not_done"
    EMBEDDING_NOT_READY = "embedding_not_ready"
    TASK_RUNNING = "task_running"


@dataclass(frozen=True, slots=True)
class ManualDecision:
    """:func:`decide_manual` 的输出。``completed_at`` 仅在 ``already_done_today`` 时给出（当日完成时间）。"""

    allowed: bool
    rejection: Optional[ManualRejection] = None
    completed_at: Optional[datetime] = None


def decide_manual(snapshot: Snapshot) -> ManualDecision:
    """手动触发判定（纯函数）。忽略检测标志；当日"失败 / 中断"不阻止手动重新触发（需求 13.7）。"""
    s = snapshot
    if s.task_running or s.initial_running:
        return ManualDecision(False, ManualRejection.TASK_RUNNING)
    if s.daily_done_today:
        return ManualDecision(False, ManualRejection.ALREADY_DONE_TODAY, s.daily_done_at)
    if not s.initial_done:
        return ManualDecision(False, ManualRejection.INITIAL_NOT_DONE)
    if not s.embedding_ready:
        return ManualDecision(False, ManualRejection.EMBEDDING_NOT_READY)
    return ManualDecision(True)


class ManualTriggerRejected(Exception):
    """手动触发被拒绝；接口层映射为 409，``code`` 为原因码。"""

    def __init__(self, code: ManualRejection, completed_at: Optional[datetime] = None) -> None:
        super().__init__(code.value)
        self.code = code
        self.completed_at = completed_at


# --------------------------------------------------------------------------- 后台循环

ConnectionFactory = Callable[[], AbstractAsyncContextManager[psycopg.AsyncConnection]]
RunDaily = Callable[[UpdateRun], Awaitable[None]]


def _local_now() -> datetime:
    return datetime.now().astimezone()


class UpdateScheduler:
    """30 秒 tick 的调度器。

    - ``connect``：返回异步连接上下文管理器的工厂（如 ``pool.connection``）；
    - ``embedding_ready``：嵌入模型是否"已就绪"；
    - ``schedule_time``：返回当前每日设定时间（设置保存后即时生效）；
    - ``run_daily``：执行一次每日更新的回调，收到刚创建的 ``running`` 记录；回调负责把记录流转到终态。
      回调抛出异常，或返回时记录仍为 ``running``，调度器把记录标记为"失败"并记录原因；
      调度器停止（任务被取消）时把记录标记为"中断"。
    """

    def __init__(
        self,
        connect: ConnectionFactory,
        *,
        embedding_ready: Callable[[], bool],
        run_daily: RunDaily,
        schedule_time: Callable[[], time] = lambda: DEFAULT_SCHEDULE_TIME,
        clock: Callable[[], datetime] = _local_now,
        tick_seconds: float = TICK_SECONDS,
    ) -> None:
        self._connect = connect
        self._embedding_ready = embedding_ready
        self._run_daily = run_daily
        self._schedule_time = schedule_time
        self._clock = clock
        self._tick_seconds = tick_seconds

        self._startup_pending = False
        self._schedule_pending = False
        self._armed_date: Optional[date] = None
        self._lock = asyncio.Lock()
        self._loop_task: Optional[asyncio.Task[None]] = None
        self._run_task: Optional[asyncio.Task[None]] = None

    # ------------------------------------------------------------------ 状态

    @property
    def startup_check_pending(self) -> bool:
        return self._startup_pending

    @property
    def schedule_check_pending(self) -> bool:
        return self._schedule_pending

    @property
    def running(self) -> bool:
        return self._loop_task is not None and not self._loop_task.done()

    def request_startup_check(self) -> None:
        """置位启动检测标志（健康检查通过后调用一次）。"""
        self._startup_pending = True

    # ------------------------------------------------------------------ 生命周期

    async def start(self, *, startup_check: bool = True, recover: bool = True) -> None:
        """启动后台循环。

        ``recover``：先把遗留的 ``running`` 每日更新置为"中断"（需求 13.8）；
        ``startup_check``：置位启动检测标志（健康检查通过后启动时为 True）。
        """
        if self.running:
            return
        if recover:
            async with self._connect() as conn:
                interrupted = await update_repo.interrupt_stale_daily_runs(conn)
            if interrupted:
                _log.info("已将 %d 条遗留的执行中每日更新置为中断", len(interrupted))
        if startup_check:
            self.request_startup_check()
        self._loop_task = asyncio.create_task(self._loop(), name="update-scheduler")

    async def stop(self) -> None:
        """停止循环；执行中的每日更新被取消并标记为"中断"。"""
        tasks = [t for t in (self._loop_task, self._run_task) if t is not None and not t.done()]
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._loop_task = None
        self._run_task = None

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - 数据库暂时不可用等不应让循环退出，标志保留，下个 tick 重判
                _log.exception("Update_Scheduler tick 失败，将在下一个 tick 重试")
            await asyncio.sleep(self._tick_seconds)

    # ------------------------------------------------------------------ 判定与触发

    async def _load_snapshot(self, conn: psycopg.AsyncConnection, now: datetime) -> Snapshot:
        running = await update_repo.get_running_run(conn)
        done = await update_repo.get_daily_done_run(conn, now.date())
        initial_done = await update_repo.get_build_completion(conn) is not None
        return Snapshot(
            now=now,
            initial_done=initial_done,
            initial_running=running is not None and running.kind == "initial",
            task_running=running is not None,
            embedding_ready=bool(self._embedding_ready()),
            daily_done_today=done is not None,
            daily_done_at=done.ended_at if done else None,
            schedule_time=self._schedule_time(),
            startup_check_pending=self._startup_pending,
            schedule_check_pending=self._schedule_pending,
            schedule_armed_date=self._armed_date,
        )

    async def tick(self) -> Decision:
        """执行一次自动判定；触发时创建记录并启动后台执行。返回本次判定结果。"""
        async with self._lock:
            now = self._clock()
            async with self._connect() as conn:
                snapshot = await self._load_snapshot(conn, now)
                decision = decide(snapshot)
                self._apply(decision)
                if decision.trigger is None:
                    return decision
                try:
                    run = await update_repo.create_run(
                        conn, "daily", decision.trigger.value, now.date(), started_at=now
                    )
                except update_repo.RunAlreadyRunning:
                    # 并发兜底：别处刚开始了任务，保留标志等下一个 tick
                    self._restore_pending(decision.trigger)
                    return replace(decision, trigger=None, reason=DecisionReason.DEFERRED_TASK_RUNNING)
            self._launch(run)
            return decision

    def _apply(self, decision: Decision) -> None:
        self._startup_pending = decision.startup_check_pending
        self._schedule_pending = decision.schedule_check_pending
        self._armed_date = decision.schedule_armed_date

    def _restore_pending(self, source: TriggerSource) -> None:
        if source is TriggerSource.STARTUP:
            self._startup_pending = True
        else:
            self._schedule_pending = True

    async def trigger_manual(self) -> UpdateRun:
        """手动触发当日更新。不满足条件抛出 :class:`ManualTriggerRejected`（409 原因码）。"""
        async with self._lock:
            now = self._clock()
            async with self._connect() as conn:
                decision = decide_manual(await self._load_snapshot(conn, now))
                if not decision.allowed:
                    assert decision.rejection is not None
                    raise ManualTriggerRejected(decision.rejection, decision.completed_at)
                try:
                    run = await update_repo.create_run(
                        conn, "daily", "manual", now.date(), started_at=now
                    )
                except update_repo.RunAlreadyRunning:
                    raise ManualTriggerRejected(ManualRejection.TASK_RUNNING) from None
            # 手动触发后，同一自然日已处理的待检测标志不再需要（该次更新结束后若失败仍不自动重试）
            self._startup_pending = False
            self._schedule_pending = False
            self._launch(run)
            return run

    # ------------------------------------------------------------------ 后台执行

    def _launch(self, run: UpdateRun) -> None:
        self._run_task = asyncio.create_task(self._supervise(run), name=f"daily-update-{run.id}")

    async def _supervise(self, run: UpdateRun) -> None:
        try:
            await self._run_daily(run)
        except asyncio.CancelledError:
            await self._finalize(run.id, "interrupted", None)
            raise
        except Exception as exc:  # noqa: BLE001
            _log.exception("每日更新执行出错")
            await self._finalize(run.id, "failed", f"更新流程异常终止：{type(exc).__name__}: {exc}")
        else:
            await self._finalize(run.id, "failed", "更新流程未正常结束")

    async def _finalize(self, run_id: str, status: str, reason: Optional[str]) -> None:
        """仅当记录仍为 ``running`` 时流转（回调已自行流转到终态则什么都不做）。"""
        try:
            async with self._connect() as conn:
                try:
                    await update_repo.finish_run(conn, run_id, status, failure_reason=reason)
                except update_repo.RunNotRunning:
                    pass  # 回调已自行流转到终态
        except Exception:  # noqa: BLE001
            _log.exception("无法写入更新记录终态（%s）", status)
