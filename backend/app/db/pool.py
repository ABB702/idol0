"""PostgreSQL 异步连接池（psycopg3 + psycopg_pool）与 pgvector 类型注册。

- DSN 取自 ``AppConfig.db_dsn``（环境变量 ``IDOL0_DB_DSN``）。
- 连接失败统一抛出 :class:`DatabaseUnavailable`，其 ``info`` 为脱敏的连接信息（不含密码），供 /health 使用。
- Windows 上 psycopg 异步模式不支持 ProactorEventLoop，必须运行在 SelectorEventLoop 上。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg.conninfo import conninfo_to_dict
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from app.config import AppConfig

logger = logging.getLogger(__name__)

# 迁移与扩展引导共用的 advisory lock 键（任意固定 bigint）
MIGRATION_LOCK_KEY = 0x1D01_0000_0001

# 迁移运行器与连接池引导都需要的扩展（顺序固定）
EXTENSION_SQL: tuple[str, ...] = (
    "CREATE EXTENSION IF NOT EXISTS vector",
    "CREATE EXTENSION IF NOT EXISTS pg_jieba",
    "CREATE EXTENSION IF NOT EXISTS pgcrypto",
)

DEFAULT_CONNECT_TIMEOUT = 5  # 秒
DEFAULT_OPEN_TIMEOUT = 10.0  # 秒


@dataclass(frozen=True)
class DbConnInfo:
    """脱敏的连接信息：主机、端口、库名、用户名；绝不包含密码。"""

    host: str
    port: int
    name: str
    user: str

    def to_dict(self) -> dict[str, Any]:
        return {"host": self.host, "port": self.port, "name": self.name, "user": self.user}


class DatabaseUnavailable(RuntimeError):
    """数据库不可达、认证失败或未配置 DSN。``info`` 为脱敏连接信息（DSN 缺失时为 None）。"""

    def __init__(self, message: str, info: DbConnInfo | None = None) -> None:
        super().__init__(message)
        self.info = info


def parse_conn_info(dsn: str) -> DbConnInfo:
    """从 DSN 提取脱敏信息。DSN 无法解析时抛出 ``ValueError``（消息不含 DSN 原文）。"""
    try:
        parts = conninfo_to_dict(dsn)
    except psycopg.ProgrammingError as exc:
        raise ValueError("无法解析数据库连接串") from exc
    host = str(parts.get("host") or parts.get("hostaddr") or "localhost")
    # host 可能是逗号分隔的多主机，仅取第一个
    host = host.split(",")[0]
    port_text = str(parts.get("port") or "5432").split(",")[0]
    try:
        port = int(port_text)
    except ValueError:
        port = 5432
    return DbConnInfo(
        host=host,
        port=port,
        name=str(parts.get("dbname") or parts.get("user") or ""),
        user=str(parts.get("user") or ""),
    )


def conn_info_from_config(config: AppConfig) -> DbConnInfo | None:
    """配置中的脱敏连接信息；未配置 DSN 或无法解析时返回 None。"""
    if not config.db_dsn:
        return None
    try:
        return parse_conn_info(config.db_dsn)
    except ValueError:
        return None


def _describe(exc: BaseException) -> str:
    """异常的简短描述，剔除可能出现的 DSN 片段（psycopg 的错误消息本身不含密码）。"""
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _require_dsn(config: AppConfig) -> str:
    if not config.db_dsn:
        raise DatabaseUnavailable("未配置数据库连接串（环境变量 IDOL0_DB_DSN）")
    return config.db_dsn


async def ensure_extensions(conn: psycopg.AsyncConnection) -> None:
    """在已持有 advisory lock 的 autocommit 连接上补齐扩展（并发安全由调用方的锁保证）。"""
    for statement in EXTENSION_SQL:
        await conn.execute(statement)  # type: ignore[arg-type]


async def _bootstrap_extensions(dsn: str, info: DbConnInfo | None) -> None:
    """打开连接池之前补齐扩展：register_vector_async 要求 vector 类型已存在。"""
    try:
        async with await psycopg.AsyncConnection.connect(
            dsn, autocommit=True, connect_timeout=DEFAULT_CONNECT_TIMEOUT
        ) as conn:
            await conn.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
            try:
                await ensure_extensions(conn)
            finally:
                await conn.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_KEY,))
    except psycopg.OperationalError as exc:
        raise DatabaseUnavailable(f"无法连接数据库：{_describe(exc)}", info) from exc


async def _configure(conn: psycopg.AsyncConnection) -> None:
    """每条新连接创建后注册 pgvector 类型（vector 列与 Python list / numpy 互转）。"""
    await register_vector_async(conn)


async def create_pool(
    config: AppConfig,
    *,
    min_size: int = 1,
    max_size: int = 10,
    open_timeout: float = DEFAULT_OPEN_TIMEOUT,
    bootstrap_extensions: bool = True,
) -> AsyncConnectionPool:
    """创建并打开连接池。失败抛出 :class:`DatabaseUnavailable`。

    ``bootstrap_extensions`` 为真时先补齐 vector / pg_jieba / pgcrypto 扩展，使全新数据库
    也能完成 pgvector 类型注册；表结构仍由迁移运行器负责。
    """
    dsn = _require_dsn(config)
    info = conn_info_from_config(config)
    if bootstrap_extensions:
        await _bootstrap_extensions(dsn, info)

    pool = AsyncConnectionPool(
        dsn,
        min_size=min_size,
        max_size=max_size,
        open=False,
        configure=_configure,
        check=AsyncConnectionPool.check_connection,
        kwargs={"connect_timeout": DEFAULT_CONNECT_TIMEOUT},
        name="idol0-db",
    )
    try:
        await pool.open(wait=True, timeout=open_timeout)
    except (PoolTimeout, psycopg.Error) as exc:
        await pool.close()
        raise DatabaseUnavailable(f"无法建立数据库连接池：{_describe(exc)}", info) from exc
    return pool


async def check_pool(pool: AsyncConnectionPool, *, timeout: float = 3.0) -> bool:
    """/health 使用：执行 ``SELECT 1``，成功返回 True，任何失败返回 False（不抛出）。"""
    try:
        async with pool.connection(timeout=timeout) as conn:
            await conn.execute("SELECT 1")
        return True
    except Exception as exc:  # noqa: BLE001 - 健康检查不得因数据库故障而抛出
        logger.warning("数据库健康检查失败：%s", _describe(exc))
        return False
