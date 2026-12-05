"""服务 lifespan 集成测试（真实数据库）：迁移、pg_jieba 自检、启动自愈、轨迹清理、装配与 /health。

Validates: Requirements 1.8, 9.9, 13.8, 19.3, 20.2
"""

from __future__ import annotations

import types
from datetime import date
from pathlib import Path

import httpx
import psycopg
import pytest
from psycopg_pool import AsyncConnectionPool

from app import services
from app.config import VERSION, AppConfig
from app.db import chat_repo, eval_repo, update_repo
from app.main import create_app

TOKEN = "test-token-0123456789abcdef"
BASE_URL = "http://127.0.0.1:8765"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


async def _seed_stale_state(pool: AsyncConnectionPool) -> dict[str, str]:
    """写入上次进程异常退出会遗留的记录，以及一条 30 天前的执行轨迹。"""
    async with pool.connection() as conn:
        conv = await chat_repo.create_conversation(conn, "自愈测试")
        user = await chat_repo.save_message(conn, conv.id, "user", "你好")
        generating = await chat_repo.save_message(conn, conv.id, "assistant", "部分内容", reply_to=user.id)
        assert generating.status == "generating"
        user2 = await chat_repo.save_message(conn, conv.id, "user", "再问一次")
        done = await chat_repo.save_message(
            conn, conv.id, "assistant", "完整回复", reply_to=user2.id, status="completed", answer_path="kb"
        )
        await eval_repo.create_evaluation(conn, done.id, "再问一次")
        run = await update_repo.create_run(conn, "daily", "startup", date(2025, 3, 10))
        await conn.execute(
            "INSERT INTO execution_traces (kind, ref_id, created_at) VALUES"
            " ('chat', gen_random_uuid(), now() - interval '30 days'),"
            " ('chat', gen_random_uuid(), now())"
        )
    return {"generating": generating.id, "done": done.id, "run": run.id}


async def test_lifespan_migrates_heals_wires_and_reports_health(
    db_dsn: str, db_pool: AsyncConnectionPool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = await _seed_stale_state(db_pool)

    seen: dict[str, object] = {}

    def register(container: services.ServiceContainer) -> None:
        seen["pool_ready"] = container.pool is not None and container.pg_jieba_ok
        seen["settings_store"] = container.settings_store
        container.on_shutdown(lambda: seen.setdefault("closed", True))

    monkeypatch.setattr(
        services, "discover_wiring_modules", lambda: [types.SimpleNamespace(__name__="fake", register=register)]
    )

    app = create_app(AppConfig(api_token=TOKEN, db_dsn=db_dsn, data_dir=tmp_path), request_shutdown=lambda: None)
    async with app.router.lifespan_context(app):
        container = app.state.services
        assert container.heal.messages_failed == 1
        assert container.heal.evaluations_failed == 1
        assert container.heal.daily_runs_interrupted == 1
        assert container.purged_traces == 1
        assert seen["pool_ready"] is True and seen["settings_store"] is not None

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as client:
            r = await client.get("/health", headers=AUTH)
        body = r.json()
        assert r.status_code == 200
        assert body["status"] == "ok" and body["version"] == VERSION
        assert body["pg_jieba"] == {"ok": True} and body["log_write_ok"] is True
        assert body["db"]["ok"] is True and body["db"]["user"] and body["db"]["name"]
        assert "password" not in r.text.lower() and "pwd" not in r.text.lower()

    assert seen.get("closed") is True
    assert container.pool.closed

    async with db_pool.connection() as conn:
        msg = await chat_repo.get_message(conn, ids["generating"])
        assert (msg.status, msg.error_message) == ("failed", services.INTERRUPTED_MESSAGE)
        ev = await eval_repo.get_evaluation(conn, ids["done"])
        assert ev.status == "failed"
        run = await update_repo.get_run(conn, ids["run"])
        assert run.status == "interrupted" and run.ended_at is not None
        cur = await conn.execute("SELECT count(*) FROM execution_traces")
        assert (await cur.fetchone())[0] == 1


async def test_lifespan_is_idempotent_on_clean_database(db_dsn: str, db_pool: AsyncConnectionPool, tmp_path: Path) -> None:
    app = create_app(AppConfig(api_token=TOKEN, db_dsn=db_dsn, data_dir=tmp_path), request_shutdown=lambda: None)
    for _ in range(2):
        async with app.router.lifespan_context(app):
            container = app.state.services
            assert container.db_error is None
            assert container.pg_jieba_ok is True
            assert container.heal == services.HealReport()
            assert (await container.health())["status"] == "ok"


async def test_pg_jieba_check_reflects_availability(db_pool: AsyncConnectionPool) -> None:
    assert await services.check_pg_jieba(db_pool) is True

    class _BrokenPool:
        def connection(self, **_: object):
            raise psycopg.OperationalError("down")

    assert await services.check_pg_jieba(_BrokenPool()) is False  # type: ignore[arg-type]
