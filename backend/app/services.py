"""服务容器与应用 lifespan（任务 3.7；需求 1.8、9.9、13.8、19.3、20.2、20.8）。

``service_lifespan(app)`` 由 :mod:`app.main` 的 lifespan 进入，按固定顺序执行：

1. 初始化日志（按自然日写入 ``<data_dir>/logs``）并清理过期日志；
2. 建立数据库连接池；
3. 执行迁移；
4. pg_jieba 可用性自检（``to_tsvector('jiebacfg', '测试')``）；
5. 启动自愈：遗留 ``generating`` 消息 → ``failed``、遗留 ``running`` 评测 → ``failed``、
   遗留 ``running`` 的每日更新 → ``interrupted``；
6. 清理 14 天前的执行轨迹；
7. 通过 ``pkgutil`` 依次调用 ``app/wiring/`` 下各模块的 ``register(container)``。

数据库不可达（含未配置 DSN、迁移失败、事件循环不兼容）不会让进程退出：容器记录原因，
``/health`` 的 ``db.ok`` 为 ``false``，由 Electron 主进程向用户展示（需求 1.8）；此时第 3–7 步跳过。

``register(container)`` 可以是同步或异步函数；返回值若是可调用对象，则作为关闭回调登记。
也可调用 ``container.on_shutdown(cb)``。关闭回调按登记的逆序执行，单个回调失败不影响其余回调。
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import logging
import pkgutil
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from fastapi import FastAPI
from psycopg_pool import AsyncConnectionPool

from app import wiring as wiring_package
from app.config import VERSION, AppConfig
from app.db.migrate import run_migrations
from app.db.pool import (
    DatabaseUnavailable,
    DbConnInfo,
    _describe,
    check_pool,
    conn_info_from_config,
    create_pool,
)
from app.db.update_repo import interrupt_stale_daily_runs
from app.events import EventBus
from app.logging_setup import DailyFileHandler, is_log_write_ok, setup_logging, uninstall_logging
from app.redact import set_known_api_keys
from app.settings.secrets import SecretStore
from app.settings.store import SettingsStore
from app.trace import purge_older_than

logger = logging.getLogger(__name__)

LOG_SUBDIR = "logs"
TRACE_RETENTION_DAYS = 14
INTERRUPTED_MESSAGE = "应用中断"

ShutdownCallback = Callable[[], Awaitable[None] | None]


@dataclass
class HealReport:
    """启动自愈的处理条数（便于日志与测试断言）。"""

    messages_failed: int = 0
    evaluations_failed: int = 0
    daily_runs_interrupted: int = 0


@dataclass
class ServiceContainer:
    """后端服务的共享容器。装配模块通过 ``provide`` / ``get`` 交换服务对象。"""

    config: AppConfig
    event_bus: EventBus
    pool: AsyncConnectionPool | None = None
    conn_info: DbConnInfo | None = None
    db_error: str | None = None  # 启动期数据库失败原因（不含密码）
    pg_jieba_ok: bool = False
    secrets: SecretStore = field(default_factory=SecretStore)
    settings_store: SettingsStore | None = None
    log_handler: DailyFileHandler | None = None
    heal: HealReport = field(default_factory=HealReport)
    purged_traces: int = 0
    wiring_errors: dict[str, str] = field(default_factory=dict)
    _services: dict[str, Any] = field(default_factory=dict, repr=False)
    _shutdown: list[ShutdownCallback] = field(default_factory=list, repr=False)

    # ---- 服务注册表 ----
    def provide(self, name: str, service: Any) -> None:
        """登记服务对象；重复登记同名服务视为装配错误。"""
        if name in self._services:
            raise ValueError(f"服务已登记：{name}")
        self._services[name] = service

    def get(self, name: str) -> Any:
        try:
            return self._services[name]
        except KeyError:
            raise KeyError(f"服务未登记：{name}") from None

    def has(self, name: str) -> bool:
        return name in self._services

    def on_shutdown(self, callback: ShutdownCallback) -> None:
        self._shutdown.append(callback)

    async def run_shutdown_callbacks(self) -> None:
        while self._shutdown:
            callback = self._shutdown.pop()  # 后登记者先执行
            try:
                result = callback()
                if inspect.isawaitable(result):
                    await result
            except Exception:  # noqa: BLE001 - 单个回调失败不得阻止其余清理
                logger.exception("关闭回调执行失败")

    # ---- 健康检查 ----
    @property
    def db_ready(self) -> bool:
        """启动期已建立连接池并完成迁移（运行期连通性见 :meth:`health`）。"""
        return self.pool is not None

    async def health(self) -> dict[str, Any]:
        """``/health`` 返回体；不包含密码。"""
        db_ok = self.pool is not None and await check_pool(self.pool)
        info = self.conn_info.to_dict() if self.conn_info else {"host": None, "port": None, "name": None, "user": None}
        return {
            "status": "ok",  # 后端进程存活；数据库状态见 db.ok
            "db": {"ok": db_ok, **info},
            "pg_jieba": {"ok": self.pg_jieba_ok and db_ok},
            "log_write_ok": is_log_write_ok(),
            "version": VERSION,
        }


# --------------------------------------------------------------------------- 启动步骤


async def check_pg_jieba(pool: AsyncConnectionPool) -> bool:
    """``to_tsvector('jiebacfg', '测试')`` 能执行且结果非空即视为可用（需求 9.9）。"""
    try:
        async with pool.connection(timeout=5.0) as conn:
            cur = await conn.execute("SELECT to_tsvector('jiebacfg', '测试')::text")
            row = await cur.fetchone()
        return bool(row and row[0])
    except Exception as exc:  # noqa: BLE001 - 扩展缺失 / 配置不存在都归为不可用
        logger.error("pg_jieba 自检失败：%s", _describe(exc))
        return False


async def heal_stale_state(pool: AsyncConnectionPool) -> HealReport:
    """启动自愈（需求 13.8、17、18）：上次进程异常退出后遗留的"进行中"记录改为终态。"""
    report = HealReport()
    async with pool.connection() as conn:
        cur = await conn.execute(
            "UPDATE messages SET status = 'failed', error_category = 'other', error_message = %s"
            " WHERE role = 'assistant' AND status = 'generating'",
            (INTERRUPTED_MESSAGE,),
        )
        report.messages_failed = cur.rowcount
        cur = await conn.execute(
            "UPDATE evaluations SET status = 'failed', completed_at = now() WHERE status = 'running'"
        )
        report.evaluations_failed = cur.rowcount
        report.daily_runs_interrupted = len(await interrupt_stale_daily_runs(conn))
    return report


def _loop_incompatible_with_psycopg() -> bool:
    """Windows 上 psycopg 异步模式不支持 ProactorEventLoop（uvicorn 在 Windows 默认使用它）。"""
    return sys.platform == "win32" and type(asyncio.get_running_loop()).__name__ == "ProactorEventLoop"


async def _open_database(container: ServiceContainer) -> None:
    """建池并迁移；任何失败都只记录原因，不抛出。"""
    config = container.config
    if not config.db_dsn:
        container.db_error = "未配置数据库连接串（环境变量 IDOL0_DB_DSN）"
        logger.error(container.db_error)
        return
    if _loop_incompatible_with_psycopg():
        container.db_error = (
            "事件循环为 ProactorEventLoop，psycopg 异步模式不可用；"
            "请使用 `--loop app.main:selector_loop_factory` 启动 uvicorn"
        )
        logger.error(container.db_error)
        return
    pool: AsyncConnectionPool | None = None
    try:
        pool = await create_pool(config)
        applied = await run_migrations(config.db_dsn)
        if applied:
            logger.info("已应用数据库迁移：%s", applied)
    except DatabaseUnavailable as exc:
        container.db_error = str(exc)
        if exc.info is not None:
            container.conn_info = exc.info
    except Exception as exc:  # noqa: BLE001 - 迁移 SQL 错误等同样降级为数据库不可用
        container.db_error = f"数据库初始化失败：{_describe(exc)}"
    if container.db_error is not None:
        logger.error("数据库不可用：%s", container.db_error)
        if pool is not None:
            await pool.close()
        return
    container.pool = pool


async def _load_settings(container: ServiceContainer) -> None:
    """创建设置存储，并把已保存的 API Key 登记给日志脱敏（需求 2.12）。"""
    assert container.pool is not None
    store = SettingsStore(container.pool, container.secrets)
    container.settings_store = store
    try:
        settings = await store.load()
        set_known_api_keys([settings.deepseek.api_key])
    except Exception as exc:  # noqa: BLE001 - 凭据管理器不可用不应阻止启动
        logger.warning("读取设置失败：%s", _describe(exc))


SERVICE_LLM_CLIENT = "llm_client"


def ensure_llm_client(container: ServiceContainer) -> Any:
    """取共享的 LLM_Client；尚未创建时基于设置存储创建并登记（每次调用读取最新设置，需求 2.11）。"""
    if container.has(SERVICE_LLM_CLIENT):
        return container.get(SERVICE_LLM_CLIENT)
    from app.llm.client import LLMClient

    store = container.settings_store
    if store is None:
        raise RuntimeError("设置存储尚未初始化，无法创建 LLM_Client")
    client = LLMClient(lambda: store.current.deepseek)
    container.provide(SERVICE_LLM_CLIENT, client)
    container.on_shutdown(client.aclose)
    return client


def discover_wiring_modules() -> list[ModuleType]:
    """导入 ``app.wiring`` 下的公开子模块（按名称排序）；单个模块导入失败只记录，不影响其余模块。"""
    modules: list[ModuleType] = []
    for info in sorted(pkgutil.iter_modules(wiring_package.__path__), key=lambda i: i.name):
        if info.name.startswith("_"):
            continue
        name = f"{wiring_package.__name__}.{info.name}"
        try:
            modules.append(importlib.import_module(name))
        except Exception:  # noqa: BLE001
            logger.exception("装配模块导入失败：%s", name)
    return modules


async def run_wiring(container: ServiceContainer) -> None:
    """依次调用各装配模块的 ``register(container)``；失败的模块记入 ``wiring_errors`` 后继续。"""
    for module in discover_wiring_modules():
        register = getattr(module, "register", None)
        if register is None:
            logger.warning("装配模块 %s 未导出 register，已跳过", module.__name__)
            continue
        try:
            result = register(container)
            if inspect.isawaitable(result):
                result = await result
            if callable(result):
                container.on_shutdown(result)
        except Exception as exc:  # noqa: BLE001
            container.wiring_errors[module.__name__] = _describe(exc)
            logger.exception("装配失败：%s", module.__name__)


# --------------------------------------------------------------------------- lifespan


@asynccontextmanager
async def service_lifespan(app: FastAPI) -> AsyncIterator[ServiceContainer]:
    config: AppConfig = app.state.config
    bus: EventBus = app.state.event_bus

    def _on_log_write_failure(reason: str) -> None:
        bus.publish("log_write_failed", {"reason": reason})

    container = ServiceContainer(config=config, event_bus=bus, conn_info=conn_info_from_config(config))
    app.state.services = container
    container.log_handler = setup_logging(config.data_dir / LOG_SUBDIR, on_write_failure=_on_log_write_failure)
    logger.info("后端启动，版本 %s", VERSION)
    try:
        await _open_database(container)
        if container.pool is not None:
            pool = container.pool
            container.pg_jieba_ok = await check_pg_jieba(pool)
            await _load_settings(container)
            try:
                container.heal = await heal_stale_state(pool)
                logger.info("启动自愈：%s", container.heal)
            except Exception as exc:  # noqa: BLE001
                logger.error("启动自愈失败：%s", _describe(exc))
            try:
                container.purged_traces = await purge_older_than(pool, TRACE_RETENTION_DAYS)
            except Exception as exc:  # noqa: BLE001
                logger.error("清理过期执行轨迹失败：%s", _describe(exc))
            await run_wiring(container)
        else:
            logger.warning("数据库不可用，已跳过迁移、自愈与服务装配")
        yield container
    finally:
        logger.info("后端关闭")
        await container.run_shutdown_callbacks()
        if container.pool is not None:
            await container.pool.close()
        uninstall_logging()
