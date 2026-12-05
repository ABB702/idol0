"""验收检查脚本（任务 20.2；需求 5.6、13.3、21.1）。

连接数据库并以**只读**方式输出验收所需的关键信息，供用户在手动验收时运行：

- 迁移版本（``schema_migrations`` 中的最大序号）；
- pg_jieba 扩展是否可用（``to_tsvector('jiebacfg', ...)`` 是否成功）；
- 两个本地模型（bge-m3、bge-reranker-v2-m3）的本地模型状态与运行设备；
- 知识库文档数与 Child_Chunk 数；
- 最近若干条更新记录（每日更新 / 首次构建）；
- 最新日报日期。

本脚本不修改任何数据（只执行 SELECT 与只读探测）；各项检查相互独立，
单项失败只打印该项错误，不影响其余项。

用法（在 backend 目录下）：
    .venv/Scripts/python.exe scripts/acceptance_check.py
或：
    uv run python scripts/acceptance_check.py

环境变量 ``IDOL0_DB_DSN`` 必须指向目标数据库；``IDOL0_MODELS_DIR`` 可选（默认 ``<仓库>/models``）。
退出码：0 = 全部检查项均成功执行；1 = 至少一项检查出错。
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001
        pass

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import psycopg  # noqa: E402

from app.config import ENV_MODELS_DIR, load_config  # noqa: E402
from app.db.pool import DatabaseUnavailable, create_pool  # noqa: E402
from app.models.manifest import (  # noqa: E402
    MODEL_REPOS,
    detect_state,
    read_manifest,
    scan_local_files,
)

DEFAULT_MODELS_DIR = BACKEND_DIR.parent / "models"


class _Tally:
    """记录是否有检查项出错。"""

    ok = True

    @classmethod
    def fail(cls) -> None:
        cls.ok = False


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


async def check_migration(conn: psycopg.AsyncConnection) -> None:
    _section("迁移版本")
    try:
        cur = await conn.execute(
            "SELECT version FROM schema_migrations ORDER BY version DESC LIMIT 1"
        )
        row = await cur.fetchone()
        if row is None:
            print("schema_migrations 表为空（尚未执行任何迁移）")
        else:
            print(f"已应用的最新迁移版本：{row[0]}")
    except Exception as exc:  # noqa: BLE001
        _Tally.fail()
        print(f"查询失败：{type(exc).__name__}: {exc}")


async def check_pg_jieba(conn: psycopg.AsyncConnection) -> None:
    _section("pg_jieba 扩展")
    try:
        cur = await conn.execute("SELECT to_tsvector('jiebacfg', %s)", ("验收检查",))
        row = await cur.fetchone()
        print(f"pg_jieba 可用：是（示例分词：{row[0] if row else '?'}）")
    except Exception as exc:  # noqa: BLE001
        _Tally.fail()
        print(f"pg_jieba 不可用：{type(exc).__name__}: {exc}")


def check_models(models_dir: Path) -> None:
    _section("本地模型")
    for name in MODEL_REPOS:
        model_dir = models_dir / name
        try:
            if not model_dir.is_dir():
                print(f"{name}: 目录不存在（{model_dir}）")
                continue
            state = detect_state(read_manifest(model_dir), scan_local_files(model_dir))
            print(f"{name}: 本地模型状态 = {state.value}（{model_dir}）")
        except Exception as exc:  # noqa: BLE001
            _Tally.fail()
            print(f"{name}: 检查失败：{type(exc).__name__}: {exc}")
    print("说明：运行设备（GPU / CPU）需在应用运行时通过模型面板或 GET /models 查看。")


async def check_kb(conn: psycopg.AsyncConnection) -> None:
    _section("知识库规模")
    try:
        cur = await conn.execute("SELECT count(*) FROM documents")
        docs = (await cur.fetchone())[0]  # type: ignore[index]
        cur = await conn.execute("SELECT count(*) FROM child_chunks")
        children = (await cur.fetchone())[0]  # type: ignore[index]
        print(f"Document 数：{docs}")
        print(f"Child_Chunk 数：{children}")
    except Exception as exc:  # noqa: BLE001
        _Tally.fail()
        print(f"查询失败：{type(exc).__name__}: {exc}")


async def check_updates(conn: psycopg.AsyncConnection) -> None:
    _section("最近更新记录")
    try:
        cur = await conn.execute(
            "SELECT kind, run_date, status, started_at, ended_at "
            "FROM update_runs ORDER BY started_at DESC LIMIT 5"
        )
        rows = await cur.fetchall()
        if not rows:
            print("暂无更新记录")
        for kind, run_date, status, started, ended in rows:
            print(f"  [{kind}] {run_date} 状态={status} 开始={started} 结束={ended}")
    except Exception as exc:  # noqa: BLE001
        _Tally.fail()
        print(f"查询失败：{type(exc).__name__}: {exc}")


async def check_latest_report(conn: psycopg.AsyncConnection) -> None:
    _section("最新日报")
    try:
        cur = await conn.execute(
            "SELECT kind, report_date, status FROM daily_reports "
            "ORDER BY report_date DESC LIMIT 1"
        )
        row = await cur.fetchone()
        if row is None:
            print("暂无日报")
        else:
            print(f"最新日报：{row[1]}（类型={row[0]}，状态={row[2]}）")
    except Exception as exc:  # noqa: BLE001
        _Tally.fail()
        print(f"查询失败：{type(exc).__name__}: {exc}")


async def main_async() -> int:
    config = load_config()
    models_dir = Path(os.environ[ENV_MODELS_DIR]) if os.environ.get(ENV_MODELS_DIR) else DEFAULT_MODELS_DIR

    # 本地模型检查不依赖数据库，先执行。
    check_models(models_dir)

    try:
        pool = await create_pool(config, min_size=1, max_size=2)
    except DatabaseUnavailable as exc:
        _Tally.fail()
        info = exc.info.to_dict() if exc.info else {}
        print(f"\n数据库不可用：{exc}")
        if info:
            print(f"连接信息（不含密码）：{info}")
        return 1

    try:
        async with pool.connection() as conn:
            await check_migration(conn)
            await check_pg_jieba(conn)
            await check_kb(conn)
            await check_updates(conn)
            await check_latest_report(conn)
    finally:
        await pool.close()

    print("\n=== 完成 ===")
    print("所有检查项均已执行" if _Tally.ok else "存在检查项出错，请查看上方输出")
    return 0 if _Tally.ok else 1


def main() -> int:
    # Windows 上 psycopg 异步模式不支持 ProactorEventLoop，显式使用 SelectorEventLoop。
    loop = asyncio.SelectorEventLoop()
    try:
        return loop.run_until_complete(main_async())
    finally:
        loop.close()


if __name__ == "__main__":
    raise SystemExit(main())
