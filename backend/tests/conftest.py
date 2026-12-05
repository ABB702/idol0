"""pytest 全局配置。

- 注册并加载 hypothesis 默认配置（每个属性测试至少 100 个样例）；
- 为 psycopg 异步模式提供 Windows 可用的 SelectorEventLoop；
- 数据库夹具（连接独立测试库 ``idol0_test``，与生产库 ``idol0`` 完全隔离）：

  ``db_dsn``   会话级：确保测试库存在并已迁移，返回 DSN；数据库不可达时跳过依赖它的全部测试。
  ``db_conn``  样例级：隐式事务内的异步连接，样例结束无条件回滚（pgvector 已注册）。
  ``db_pool``  样例级：提交型连接池（供需要 AsyncConnectionPool 的代码使用），结束后清空业务表。

  hypothesis 属性测试里每个样例需要独立事务回滚时，使用 ``tests.integration.db_support`` 的
  ``isolated_conn(dsn)`` / ``rollback_scope(conn)``，同步测试体用 ``run_async`` 驱动。
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import psycopg
import pytest
import pytest_asyncio
from hypothesis import HealthCheck, settings
from psycopg_pool import AsyncConnectionPool

from app.config import AppConfig
from app.db.pool import create_pool
from tests.integration.db_support import (
    isolated_conn,
    prepare_test_database,
    reset_database,
    skip_if_unreachable,
)

settings.register_profile(
    "default",
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("default")

_DB_FIXTURES = frozenset({"db_dsn", "db_conn", "db_pool"})


def pytest_asyncio_loop_factories(config, item):
    """psycopg 异步模式在 Windows 上不支持 ProactorEventLoop，统一使用 SelectorEventLoop。"""
    return {"selector": asyncio.SelectorEventLoop}


def pytest_collection_modifyitems(config, items):
    """使用数据库夹具的测试自动打上 ``integration`` 标记，便于 ``-m "not integration"`` 排除。"""
    for item in items:
        if _DB_FIXTURES & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.integration)


@pytest.fixture(scope="session")
def db_dsn() -> str:
    """测试库 DSN（含密码，勿打印）。不可达时跳过；迁移失败则报错。"""
    return skip_if_unreachable(prepare_test_database)


@pytest_asyncio.fixture
async def db_conn(db_dsn: str) -> AsyncIterator[psycopg.AsyncConnection]:
    """事务内的异步连接；样例结束时回滚，写入的数据对其他样例不可见。"""
    async with isolated_conn(db_dsn) as conn:
        yield conn


@pytest_asyncio.fixture
async def db_pool(db_dsn: str) -> AsyncIterator[AsyncConnectionPool]:
    """已注册 pgvector 的连接池（写入会提交）；样例结束后清空业务表。"""
    pool = await create_pool(AppConfig(api_token="test", db_dsn=db_dsn), min_size=1, max_size=4)
    try:
        yield pool
    finally:
        await pool.close()
        await reset_database(db_dsn)
