"""装配知识库更新服务（任务 12.27；需求 12.1、12.6、13.1、13.2、13.7、16.7、21.13、21.14）。

登记的服务：``adapter_registry``、``initial_builder``、``daily_updater``、``update_scheduler``。

- Update_Scheduler 在健康检查通过后（lifespan 装配完成）启动 30 秒 tick 的后台循环，并置位启动检测标志；
- 首次构建：嵌入模型就绪且没有完成记录时自动开始，或恢复未完成的运行。由一个后台"看守"任务驱动：
  嵌入模型就绪状态变化后立即重新判断，另有 30 秒轮询兜底（满足"60 秒内重新判断"）；
- 嵌入模型未就绪时，每日更新与首次构建都暂缓（调度器保留待检测标志，构建在入库前阻塞并发布
  ``embedding_paused`` 事件）；
- 事件：``build_progress``（Initial_Builder）、``update_status`` / ``update_failed`` / ``report_ready``（Daily_Updater）。

``models`` 装配模块按文件名排在本模块之前，因此嵌入模型信号与客户端直接从容器取；未登记时按"未就绪"处理。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Sequence
from datetime import time
from typing import Any

from app.crawl.registry import AdapterRegistry
from app.graphs.update_graph import DailyUpdater
from app.graphs.update_nodes import EmbeddingGate
from app.models.errors import ModelNotReady
from app.models.embedding import EMBEDDING_MODEL_NAME
from app.services import ServiceContainer, ensure_llm_client
from app.update.initial_builder import InitialBuilder
from app.update.scheduler import UpdateScheduler

logger = logging.getLogger(__name__)

SERVICE_REGISTRY = "adapter_registry"
SERVICE_INITIAL_BUILDER = "initial_builder"
SERVICE_DAILY_UPDATER = "daily_updater"
SERVICE_SCHEDULER = "update_scheduler"

WATCH_POLL_SECONDS = 30.0


class _LazyEmbedder:
    def __init__(self, container: ServiceContainer) -> None:
        self._c = container

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not self._c.has("embedding"):
            raise ModelNotReady(EMBEDDING_MODEL_NAME)
        return self._c.get("embedding").encode(texts)


class _Signal:
    """嵌入模型就绪信号的容错外观：模型服务未登记时恒为未就绪。"""

    def __init__(self, container: ServiceContainer) -> None:
        self._c = container

    def _inner(self) -> Any | None:
        return self._c.get("embedding_signal") if self._c.has("embedding_signal") else None

    def is_ready(self) -> bool:
        inner = self._inner()
        return bool(inner and inner.is_ready())

    def subscribe(self, listener: Callable[[bool], None]) -> Callable[[], None]:
        inner = self._inner()
        return inner.subscribe(listener) if inner is not None else (lambda: None)


def _parse_time(value: str) -> time:
    hour, minute = value.split(":")
    return time(int(hour), int(minute))


async def _watch_initial_build(builder: InitialBuilder, signal: _Signal) -> None:
    """嵌入模型就绪后启动 / 恢复首次构建；就绪状态变化或每 30 秒重新判断一次。"""
    changed = asyncio.Event()
    unsubscribe = signal.subscribe(lambda _ready: changed.set())
    try:
        while True:
            try:
                if signal.is_ready():
                    await builder.ensure_started()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - 数据库暂时不可用等：下个周期重试
                logger.exception("首次构建启动判断失败，稍后重试")
            try:
                await asyncio.wait_for(changed.wait(), WATCH_POLL_SECONDS)
            except TimeoutError:
                pass
            changed.clear()
    finally:
        unsubscribe()


def register(container: ServiceContainer) -> Callable[[], Any]:
    pool = container.pool
    store = container.settings_store
    bus = container.event_bus
    llm = ensure_llm_client(container)
    signal = _Signal(container)
    gate = EmbeddingGate(signal, bus)
    embedder = _LazyEmbedder(container)

    registry = AdapterRegistry()
    builder = InitialBuilder(
        pool=pool, registry=registry, embedding=embedder, embedding_gate=gate, settings_provider=store.get, bus=bus
    )
    updater = DailyUpdater(
        pool=pool, registry=registry, llm=llm, embedding=embedder, embedding_gate=gate,
        settings_provider=store.get, bus=bus,
    )
    scheduler = UpdateScheduler(
        pool.connection,
        embedding_ready=signal.is_ready,
        run_daily=updater.run,
        schedule_time=lambda: _parse_time(store.current.schedule.time),
    )
    container.provide(SERVICE_REGISTRY, registry)
    container.provide(SERVICE_INITIAL_BUILDER, builder)
    container.provide(SERVICE_DAILY_UPDATER, updater)
    container.provide(SERVICE_SCHEDULER, scheduler)

    watcher: asyncio.Task[None] = asyncio.create_task(_watch_initial_build(builder, signal), name="initial-build-watch")
    starter = asyncio.create_task(scheduler.start(startup_check=True, recover=False), name="scheduler-start")

    async def shutdown() -> None:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await watcher
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await starter
        await scheduler.stop()
        await builder.aclose()
        await registry.aclose()

    return shutdown
