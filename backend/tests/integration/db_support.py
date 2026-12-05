"""数据库测试支持：独立测试库的准备、隔离连接与回滚上下文管理器。

安全约定：
- 只连接独立测试库（默认 ``idol0_test``），库名为生产库 ``idol0`` 时拒绝执行；
- 密码仅从 ``docker/.env`` 的 ``POSTGRES_PASSWORD``（或同名环境变量）读取，只在内存中拼接连接参数，
  绝不进入任何异常消息、日志或文件。
"""
from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, TypeVar

import psycopg
from psycopg import sql
from pgvector.psycopg import register_vector_async
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from app.db.migrate import run_migrations
from app.db.pool import DEFAULT_CONNECT_TIMEOUT, _describe

T = TypeVar("T")

REPO_ROOT = Path(__file__).resolve().parents[3]
DOCKER_ENV_FILE = REPO_ROOT / "docker" / ".env"

PRODUCTION_DB_NAME = "idol0"
TEST_DB_NAME = "idol0_test"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 54329
DEFAULT_USER = "idol0"
ADMIN_DB_NAME = "postgres"

# 环境变量覆盖（可选）：完整测试库 DSN；库名同样不得为生产库
ENV_TEST_DSN = "IDOL0_TEST_DB_DSN"

COMPOSE_HINT = "请先启动数据库容器：docker compose -f docker/docker-compose.yml up -d --wait"


class DatabaseUnreachable(Exception):
    """测试库不可达或缺少连接凭据；消息面向开发者，且不包含密码。"""


def run_async(coro: Awaitable[T]) -> T:
    """在同步上下文（如 hypothesis 的 ``@given`` 测试体）中运行协程，使用 Windows 可用的 SelectorEventLoop。"""

    async def _wrapper() -> T:
        return await coro

    return asyncio.run(_wrapper(), loop_factory=asyncio.SelectorEventLoop)


def _read_env_file_value(path: Path, key: str) -> str | None:
    if not path.is_file():
        return None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        if name.strip() == key:
            return value.strip().strip("'\"")
    return None


def _load_password() -> str:
    password = os.environ.get("POSTGRES_PASSWORD") or _read_env_file_value(
        DOCKER_ENV_FILE, "POSTGRES_PASSWORD"
    )
    if not password:
        raise DatabaseUnreachable(
            "未找到数据库密码（docker/.env 的 POSTGRES_PASSWORD 或同名环境变量）。" + COMPOSE_HINT
        )
    return password


def _assert_not_production(dbname: str) -> None:
    if dbname == PRODUCTION_DB_NAME:
        raise RuntimeError(f"拒绝在生产库 {PRODUCTION_DB_NAME!r} 上运行测试")


def _test_conn_params(
    *, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, dbname: str = TEST_DB_NAME
) -> dict[str, Any]:
    override = os.environ.get(ENV_TEST_DSN)
    if override:
        params: dict[str, Any] = dict(conninfo_to_dict(override))
        _assert_not_production(str(params.get("dbname") or ""))
        return params
    _assert_not_production(dbname)
    return {
        "host": host,
        "port": port,
        "user": DEFAULT_USER,
        "password": _load_password(),
        "dbname": dbname,
    }


def describe_target(params: dict[str, Any]) -> str:
    """脱敏的目标描述：host:port/dbname（不含用户密码）。"""
    return f"{params.get('host')}:{params.get('port')}/{params.get('dbname')}"


async def _ensure_database_exists(params: dict[str, Any]) -> None:
    """用管理连接（同服务器的 postgres 库）创建测试库；已存在则什么都不做。"""
    dbname = str(params["dbname"])
    _assert_not_production(dbname)
    admin_dsn = make_conninfo(**{**params, "dbname": ADMIN_DB_NAME})
    async with await psycopg.AsyncConnection.connect(
        admin_dsn, autocommit=True, connect_timeout=DEFAULT_CONNECT_TIMEOUT
    ) as admin:
        cur = await admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,))
        if await cur.fetchone() is None:
            await admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))


def prepare_test_database(**overrides: Any) -> str:
    """确保测试库存在并已迁移到最新，返回其 DSN。

    不可达时抛出 :class:`DatabaseUnreachable`（调用方据此跳过）；迁移失败则原样抛出（属于真实错误）。
    """
    params = _test_conn_params(**overrides)
    target = describe_target(params)
    try:
        run_async(_ensure_database_exists(params))
    except psycopg.OperationalError as exc:
        raise DatabaseUnreachable(f"数据库不可达（{target}）：{_describe(exc)}。{COMPOSE_HINT}") from exc
    dsn = make_conninfo(**params)
    run_async(run_migrations(dsn))
    return dsn


@asynccontextmanager
async def isolated_conn(dsn: str) -> AsyncIterator[psycopg.AsyncConnection]:
    """新建一条连接并在隐式事务中工作；退出时无条件回滚并关闭，样例间互不可见。

    适用于需要“每个样例独立事务回滚”的场景（如 hypothesis 属性测试：每个样例进入一次）。
    注意：身份列 / 序列值不会随回滚复原。
    """
    conn = await psycopg.AsyncConnection.connect(dsn, connect_timeout=DEFAULT_CONNECT_TIMEOUT)
    try:
        await register_vector_async(conn)
        yield conn
    finally:
        try:
            await conn.rollback()
        finally:
            await conn.close()


def rollback_scope(conn: psycopg.AsyncConnection):
    """在已有连接上开启“必回滚”的作用域（SAVEPOINT）：``async with rollback_scope(conn): ...``。"""
    return conn.transaction(force_rollback=True)


async def reset_database(dsn: str) -> None:
    """清空所有业务表数据（保留 schema_migrations），并把 BM25 语料统计复位；用于提交型夹具（如 db_pool）的收尾。"""
    async with await psycopg.AsyncConnection.connect(
        dsn, autocommit=True, connect_timeout=DEFAULT_CONNECT_TIMEOUT
    ) as conn:
        cur = await conn.execute(
            "SELECT quote_ident(tablename) FROM pg_tables WHERE schemaname = 'public'"
            " AND tablename NOT IN ('schema_migrations', 'bm25_corpus_stats')"
        )
        tables = [row[0] for row in await cur.fetchall()]
        if tables:
            await conn.execute(  # type: ignore[arg-type]
                "TRUNCATE " + ", ".join(tables) + " RESTART IDENTITY CASCADE"
            )
        await conn.execute("UPDATE bm25_corpus_stats SET n_docs = 0, total_len = 0 WHERE id = 1")


def skip_if_unreachable(prepare: Callable[[], str]) -> str:
    """调用 ``prepare``；若抛出 DatabaseUnreachable 则以明确提示跳过当前测试 / 夹具。"""
    import pytest

    try:
        return prepare()
    except DatabaseUnreachable as exc:
        pytest.skip(str(exc))
