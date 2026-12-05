"""设置存储集成测试（需求 2.3、2.11、7.6、22.16）：真实 settings 表 + 内存 keyring。"""
from __future__ import annotations

import psycopg
import pytest

from app.settings.schema import Settings
from app.settings.secrets import InMemoryKeyring, SecretStore, SecretStoreError
from app.settings.store import SettingsStore
from tests.integration.db_support import rollback_scope

KEY = "sk-test-0123456789abcdef"

VALID = {
    "deepseek": {"api_key": KEY, "base_url": "https://example.test/v1", "model": "m-1"},
    "chunking": {"parent_max": 2000, "child_max": 400, "overlap": 80},
    "retrieval": {"top_n": 30, "top_k": 7, "rerank_threshold": 0.35},
    "cleaning": {"similarity_threshold": 0.85, "noise_phrases": ["复制代码", "广告"]},
    "schedule": {"time": "07:30"},
    "ui": {"debug_display": True},
    "initial_build": {"sites": {"cn.vuejs.org": {"max_pages": 123, "path_keywords": ["api"]}}},
}


def _store(kr: InMemoryKeyring | None = None) -> tuple[SettingsStore, InMemoryKeyring]:
    kr = kr or InMemoryKeyring()
    return SettingsStore(None, SecretStore(kr)), kr


async def test_empty_table_returns_defaults(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        store, _ = _store()
        assert await store.load(db_conn) == Settings()


async def test_save_then_restart_reads_back_same(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        store, kr = _store()
        saved, errors = await store.save(VALID, conn=db_conn)
        assert errors == []
        assert saved.deepseek.api_key == KEY
        assert saved.initial_build.sites["cn.vuejs.org"].max_pages == 123

        # “重启”：全新 store 实例，只共享持久层（数据库 + 凭据）
        reborn, _ = _store(kr)
        assert await reborn.load(db_conn) == saved


async def test_api_key_never_written_to_database(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        store, kr = _store()
        await store.save(VALID, conn=db_conn)
        cur = await db_conn.execute("SELECT count(*) FROM settings WHERE value::text LIKE %s", (f"%{KEY}%",))
        assert (await cur.fetchone())[0] == 0
        assert SecretStore(kr).get_api_key() == KEY


async def test_invalid_save_changes_nothing(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        store, kr = _store()
        before, _ = await store.save(VALID, conn=db_conn)
        bad = {
            "deepseek": {"api_key": "sk-other"},
            "chunking": {"parent_max": 100},  # 超出范围
            "schedule": {"time": "25:99"},
        }
        current, errors = await store.save(bad, conn=db_conn)
        assert {e.field for e in errors} >= {"chunking.parent_max", "schedule.time"}
        assert current == before
        assert await _store(kr)[0].load(db_conn) == before
        assert SecretStore(kr).get_api_key() == KEY  # 凭据同样未改动


async def test_masked_key_submission_keeps_original(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        store, kr = _store()
        saved, _ = await store.save(VALID, conn=db_conn)
        masked = saved.to_public_dict()["deepseek"]["api_key"]
        again, errors = await store.save({"deepseek": {"api_key": masked}, "ui": {"debug_display": False}}, conn=db_conn)
        assert errors == []
        assert again.deepseek.api_key == KEY
        assert again.ui.debug_display is False
        assert SecretStore(kr).get_api_key() == KEY


async def test_first_save_requires_api_key(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        store, kr = _store()
        _, errors = await store.save({"chunking": {"overlap": 10}}, conn=db_conn)
        assert [(e.field, e.code) for e in errors] == [("deepseek.api_key", "required")]
        assert SecretStore(kr).get_api_key() is None
        cur = await db_conn.execute("SELECT count(*) FROM settings")
        assert (await cur.fetchone())[0] == 0


async def test_secret_failure_rolls_back_database(db_conn: psycopg.AsyncConnection) -> None:
    class Failing(InMemoryKeyring):
        def set_password(self, service_name: str, username: str, password: str) -> None:
            raise OSError("boom")

    async with rollback_scope(db_conn):
        store, _ = _store(Failing())
        with pytest.raises(SecretStoreError):
            await store.save(VALID, conn=db_conn)
        cur = await db_conn.execute("SELECT count(*) FROM settings")
        assert (await cur.fetchone())[0] == 0


async def test_database_failure_restores_previous_key(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        store, kr = _store()
        before, _ = await store.save(VALID, conn=db_conn)

        class Boom(Exception):
            pass

        orig = SecretStore.set_api_key

        def set_then_fail(self: SecretStore, key: str) -> None:
            orig(self, key)
            raise Boom

        SecretStore.set_api_key = set_then_fail  # type: ignore[method-assign]
        try:
            with pytest.raises(Boom):
                await store.save({"deepseek": {"api_key": "sk-changed-key"}}, conn=db_conn)
        finally:
            SecretStore.set_api_key = orig  # type: ignore[method-assign]
        assert SecretStore(kr).get_api_key() == KEY
        assert await _store(kr)[0].load(db_conn) == before


async def test_snapshot_taken_before_save_is_unaffected(db_conn: psycopg.AsyncConnection) -> None:
    """已取得的快照（正在处理的 URL / 页面）不受之后保存的切分、清洗配置影响；此后取的快照使用新配置。"""
    async with rollback_scope(db_conn):
        store, _ = _store()
        await store.save(VALID, conn=db_conn)
        in_flight = await store.get(db_conn)
        await store.save({"chunking": {"parent_max": 3000}, "cleaning": {"noise_phrases": ["x"]}}, conn=db_conn)
        assert in_flight.chunking.parent_max == 2000
        assert in_flight.cleaning.noise_phrases == ("复制代码", "广告")
        fresh = await store.get(db_conn)
        assert fresh.chunking.parent_max == 3000
        assert fresh.cleaning.noise_phrases == ("x",)


async def test_pool_mode_roundtrip(db_pool) -> None:
    store = SettingsStore(db_pool, SecretStore(kr := InMemoryKeyring()))
    saved, errors = await store.save(VALID)
    assert errors == []
    assert await SettingsStore(db_pool, SecretStore(kr)).load() == saved
