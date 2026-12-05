"""迁移运行器：按序号执行 ``migrations/NNNN_*.sql``，记录到 ``schema_migrations``。

- 先补齐扩展（``CREATE EXTENSION IF NOT EXISTS``），再逐个执行未应用的迁移；
- 每个迁移文件与其 ``schema_migrations`` 记录在同一事务内，失败整体回滚；
- 整个过程持有 advisory lock，多进程并发启动是安全的，已执行的迁移不会重复执行；
- 命令行：``python -m app.db.migrate``（DSN 取自环境变量 IDOL0_DB_DSN）。
"""
from __future__ import annotations

import asyncio
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg

from app.config import ENV_DB_DSN
from app.db.pool import (
    DEFAULT_CONNECT_TIMEOUT,
    MIGRATION_LOCK_KEY,
    DatabaseUnavailable,
    DbConnInfo,
    _describe,
    ensure_extensions,
    parse_conn_info,
)

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_FILE_PATTERN = re.compile(r"^(\d{4})_[A-Za-z0-9_\-]+\.sql$")


class MigrationError(RuntimeError):
    """迁移文件非法或执行失败。"""


@dataclass(frozen=True)
class Migration:
    version: int
    path: Path

    def read_sql(self) -> str:
        return self.path.read_text(encoding="utf-8")


def discover_migrations(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    """扫描迁移目录，按序号升序返回；序号重复时抛出 ``MigrationError``。"""
    found: dict[int, Migration] = {}
    for path in sorted(directory.glob("*.sql")):
        match = _FILE_PATTERN.match(path.name)
        if not match:
            raise MigrationError(f"迁移文件名不符合 NNNN_name.sql：{path.name}")
        version = int(match.group(1))
        if version in found:
            raise MigrationError(f"迁移序号重复：{version:04d}（{found[version].path.name}、{path.name}）")
        found[version] = Migration(version, path)
    return [found[v] for v in sorted(found)]


async def run_migrations(
    dsn: str,
    directory: Path = MIGRATIONS_DIR,
) -> list[int]:
    """执行全部未应用的迁移，返回本次新应用的版本号列表（幂等：全部已应用时返回空列表）。"""
    migrations = discover_migrations(directory)
    info: DbConnInfo | None
    try:
        info = parse_conn_info(dsn)
    except ValueError:
        info = None

    try:
        conn = await psycopg.AsyncConnection.connect(
            dsn, autocommit=True, connect_timeout=DEFAULT_CONNECT_TIMEOUT
        )
    except psycopg.OperationalError as exc:
        raise DatabaseUnavailable(f"无法连接数据库：{_describe(exc)}", info) from exc

    applied_now: list[int] = []
    async with conn:
        await conn.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
        try:
            await ensure_extensions(conn)
            await conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                " version integer PRIMARY KEY,"
                " applied_at timestamptz NOT NULL DEFAULT now())"
            )
            cur = await conn.execute("SELECT version FROM schema_migrations")
            applied = {row[0] for row in await cur.fetchall()}

            for migration in migrations:
                if migration.version in applied:
                    continue
                logger.info("执行迁移 %s", migration.path.name)
                try:
                    async with conn.transaction():
                        # 无参数的 execute 使用简单查询协议，允许一个文件包含多条语句
                        await conn.execute(migration.read_sql())  # type: ignore[arg-type]
                        await conn.execute(
                            "INSERT INTO schema_migrations (version) VALUES (%s)",
                            (migration.version,),
                        )
                except psycopg.Error as exc:
                    raise MigrationError(
                        f"迁移 {migration.path.name} 执行失败，已回滚：{_describe(exc)}"
                    ) from exc
                applied_now.append(migration.version)
        finally:
            await conn.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_KEY,))
    return applied_now


async def _main() -> int:
    import os

    dsn = os.environ.get(ENV_DB_DSN, "").strip()
    if not dsn:
        print(f"环境变量 {ENV_DB_DSN} 未设置", file=sys.stderr)
        return 2
    try:
        applied = await run_migrations(dsn)
    except DatabaseUnavailable as exc:
        print(f"数据库不可用：{exc}", file=sys.stderr)
        return 3
    except MigrationError as exc:
        print(f"迁移失败：{exc}", file=sys.stderr)
        return 4
    if applied:
        print("已应用迁移：" + ", ".join(f"{v:04d}" for v in applied))
    else:
        print("无需迁移，数据库已是最新")
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # psycopg 异步模式在 Windows 上不支持 ProactorEventLoop，显式使用 SelectorEventLoop
    return asyncio.run(_main(), loop_factory=asyncio.SelectorEventLoop)


if __name__ == "__main__":
    sys.exit(main())
