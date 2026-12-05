"""设置存储（需求 2.3、2.11、7.6、22.16）。

- 非密钥配置按分区（``deepseek`` 除 api_key 外、``chunking``、``retrieval`` 等）各占 ``settings`` 表一行，
  值为 JSON；API Key 经 :class:`SecretStore` 写入凭据管理器，**绝不进入数据库**。
- 保存走 :func:`app.settings.schema.apply_update`：校验失败返回全部违规字段，已存配置（数据库与凭据）不变。
- 保存成功时，数据库写入与 API Key 写入同属一次操作：任一步失败都回滚数据库，并尽力还原凭据。
- ``get()`` 返回不可变的 :class:`Settings` 快照。处理 URL / 页面的流程应在**开始处理时**取一次快照并贯穿整个
  处理过程，之后保存的新配置（切分、清洗等）只影响此后才开始处理的 URL 与页面（需求 7.6、22.16）；
  对保存之后发起的模型调用，每次调用前再取 ``get()`` 即可使用新配置（需求 2.11）。
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from app.settings.schema import FieldError, Settings, apply_update
from app.settings.secrets import SecretStore

logger = logging.getLogger(__name__)

_UPSERT_SQL = (
    "INSERT INTO settings (key, value, updated_at) VALUES (%s, %s, now()) "
    "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()"
)


class SettingsStore:
    """设置读写。``pool`` 为 ``AsyncConnectionPool``（或任何带 ``connection()`` 异步上下文的对象）。

    所有方法都可显式传入 ``conn``（测试或调用方已持有事务时使用）；不传则从 ``pool`` 借连接。
    """

    def __init__(self, pool: Any, secrets: SecretStore) -> None:
        self._pool = pool
        self._secrets = secrets
        self._lock = asyncio.Lock()  # 串行化保存，避免并发保存互相覆盖
        self._cached: Settings | None = None

    # ------------------------------------------------------------------ 读取

    async def load(self, conn: psycopg.AsyncConnection | None = None) -> Settings:
        """从数据库与凭据管理器读取最新设置并刷新缓存；表为空时返回默认值。"""
        settings = await self._load(conn)
        self._cached = settings
        return settings

    @property
    def current(self) -> Settings:
        """同步读取最近一次加载 / 保存的设置快照（尚未加载时为默认值）。

        供需要同步配置提供者的组件使用（如 ``LLMClient``）；保存成功后下一次调用即读到新值（需求 2.11）。
        """
        return self._cached if self._cached is not None else Settings()

    async def get(self, conn: psycopg.AsyncConnection | None = None) -> Settings:
        """返回当前设置快照（首次调用时读取）。"""
        if self._cached is None:
            return await self.load(conn)
        return self._cached

    async def _load(self, conn: psycopg.AsyncConnection | None) -> Settings:
        if conn is not None:
            stored = await self._read_rows(conn)
        else:
            async with self._pool.connection() as c:
                stored = await self._read_rows(c)
        api_key = await asyncio.to_thread(self._secrets.get_api_key)
        return Settings.from_storage_dict(stored, api_key=api_key or "")

    @staticmethod
    async def _read_rows(conn: psycopg.AsyncConnection) -> dict[str, Any]:
        cur = await conn.execute("SELECT key, value FROM settings")
        return {key: value for key, value in await cur.fetchall()}

    # ------------------------------------------------------------------ 保存

    async def save(
        self, request: Mapping[str, Any], conn: psycopg.AsyncConnection | None = None
    ) -> tuple[Settings, list[FieldError]]:
        """校验并保存更新请求。

        返回 ``(生效的设置, 违规列表)``：违规非空时设置即为保存前的配置，数据库与凭据均未改动。
        """
        async with self._lock:
            current = await self._load(conn)
            new, errors = apply_update(current, request)
            if errors:
                self._cached = current
                return current, errors

            old_key = current.deepseek.api_key
            key_changed = new.deepseek.api_key != old_key
            key_written: list[bool] = []  # 非空表示凭据已被改写，失败时需要还原
            try:
                if conn is not None:
                    await self._write(conn, new, key_changed, key_written)
                else:
                    async with self._pool.connection() as c:
                        await self._write(c, new, key_changed, key_written)
            except BaseException:
                if key_written:
                    await self._restore_key(old_key)
                raise
            self._cached = new
            return new, []

    async def _write(
        self, conn: psycopg.AsyncConnection, new: Settings, key_changed: bool, key_written: list[bool]
    ) -> None:
        """事务内写入各分区；最后写 API Key，使凭据写入失败时数据库一并回滚。"""
        async with conn.transaction():
            for section, value in new.to_storage_dict().items():
                await conn.execute(_UPSERT_SQL, (section, Jsonb(value)))
            if key_changed:
                key_written.append(True)  # 先标记：写入中途失败也要还原
                await asyncio.to_thread(self._secrets.set_api_key, new.deepseek.api_key)

    async def _restore_key(self, old_key: str) -> None:
        try:
            if old_key:
                await asyncio.to_thread(self._secrets.set_api_key, old_key)
            else:
                await asyncio.to_thread(self._secrets.delete_api_key)
        except Exception as exc:  # noqa: BLE001 - 还原失败只记录（不含密钥内容）
            logger.error("保存设置失败后还原 API Key 失败：%s", type(exc).__name__)

