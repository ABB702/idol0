"""迁移幂等、rebuild_bm25_stats()、数据库夹具回滚隔离与不可达跳过逻辑的集成测试。

**Validates: Requirements 5.5, 9.1**
"""
from __future__ import annotations

import psycopg
import pytest

from app.db.migrate import MIGRATIONS_DIR, run_migrations
from tests.integration.db_support import (
    COMPOSE_HINT,
    PRODUCTION_DB_NAME,
    DatabaseUnreachable,
    _assert_not_production,
    isolated_conn,
    prepare_test_database,
    rollback_scope,
    skip_if_unreachable,
)

# --------------------------------------------------------------------------- 不可达跳过（无需真的断网）


def test_prepare_test_database_unreachable_raises_with_hint() -> None:
    # 端口 1 无服务监听：连接被拒绝，应转换为 DatabaseUnreachable，且消息不含密码
    with pytest.raises(DatabaseUnreachable) as excinfo:
        prepare_test_database(port=1)
    message = str(excinfo.value)
    assert COMPOSE_HINT in message
    assert "127.0.0.1:1/idol0_test" in message
    assert "password" not in message.lower()


def test_skip_if_unreachable_converts_to_skip() -> None:
    def unreachable() -> str:
        raise DatabaseUnreachable("数据库不可达（示例）。" + COMPOSE_HINT)

    with pytest.raises(pytest.skip.Exception) as excinfo:
        skip_if_unreachable(unreachable)
    assert COMPOSE_HINT in str(excinfo.value)


def test_skip_if_unreachable_passes_dsn_through() -> None:
    assert skip_if_unreachable(lambda: "dsn-value") == "dsn-value"


def test_production_database_is_refused() -> None:
    with pytest.raises(RuntimeError):
        _assert_not_production(PRODUCTION_DB_NAME)


# --------------------------------------------------------------------------- 迁移


async def test_migrations_are_idempotent(db_dsn: str) -> None:
    assert await run_migrations(db_dsn) == []
    assert await run_migrations(db_dsn) == []
    async with isolated_conn(db_dsn) as conn:
        cur = await conn.execute("SELECT version FROM schema_migrations ORDER BY version")
        assert [row[0] for row in await cur.fetchall()] == [1, 2]
        cur = await conn.execute("SELECT count(*) FROM pg_proc WHERE proname = 'rebuild_bm25_stats'")
        assert (await cur.fetchone())[0] == 1


async def test_0002_sql_can_be_reexecuted(db_conn: psycopg.AsyncConnection) -> None:
    sql_text = (MIGRATIONS_DIR / "0002_bm25_maintenance.sql").read_text(encoding="utf-8")
    await db_conn.execute(sql_text)  # type: ignore[arg-type]
    await db_conn.execute(sql_text)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- rebuild_bm25_stats()

_ZERO_TAIL_VECTOR = "(ARRAY[1]::real[] || array_fill(0::real, ARRAY[1023]))::vector(1024)"


async def _insert_chunks(conn: psycopg.AsyncConnection, tsv_literals: list[str]) -> None:
    """插入一篇文档、一个 Parent 与若干 Child（每个 Child 的 tsv 由字面量给出）。"""
    cur = await conn.execute(
        "INSERT INTO documents (source_url, source_site, crawled_at, topic, ingest_batch,"
        " content_hash, simhash, markdown)"
        " VALUES (%s, 'test', now(), 'ai', '首次构建', repeat('a', 64), B'0'::bit(64), 'md')"
        " RETURNING id",
        (f"https://example.test/{len(tsv_literals)}/{id(tsv_literals)}",),
    )
    doc_id = (await cur.fetchone())[0]
    cur = await conn.execute(
        "INSERT INTO parent_chunks (document_id, seq, content) VALUES (%s, 1, 'p') RETURNING id",
        (doc_id,),
    )
    parent_id = (await cur.fetchone())[0]
    for seq, literal in enumerate(tsv_literals, start=1):
        await conn.execute(
            "INSERT INTO child_chunks (parent_id, document_id, seq, content, embedding, tsv)"
            f" VALUES (%s, %s, %s, 'c', {_ZERO_TAIL_VECTOR}, %s::tsvector)",
            (parent_id, doc_id, seq, literal),
        )


async def _stats(conn: psycopg.AsyncConnection) -> tuple[dict[str, int], tuple[int, int], list[int]]:
    cur = await conn.execute("SELECT term, df FROM bm25_term_stats")
    terms = {row[0]: row[1] for row in await cur.fetchall()}
    cur = await conn.execute("SELECT n_docs, total_len FROM bm25_corpus_stats WHERE id = 1")
    corpus = tuple(await cur.fetchone())
    cur = await conn.execute("SELECT doc_len FROM child_chunks ORDER BY id")
    return terms, corpus, [row[0] for row in await cur.fetchall()]  # type: ignore[return-value]


async def test_rebuild_recovers_trigger_accumulated_stats(db_conn: psycopg.AsyncConnection) -> None:
    # 先清空，确保从一致的空状态开始（级联删除会经触发器递减统计）
    await db_conn.execute("DELETE FROM documents")
    await db_conn.execute("SELECT rebuild_bm25_stats()")

    await _insert_chunks(
        db_conn,
        [
            "'java':1,2 '线程':3 'spring':4",
            "'java':1 '索引':2,3,4",
            "'spring':1 'boot':2 '线程':3",
        ],
    )
    expected = await _stats(db_conn)
    terms, corpus, doc_lens = expected
    assert doc_lens == [4, 4, 3]
    assert corpus == (3, 11)
    assert terms == {"java": 2, "线程": 2, "spring": 2, "索引": 1, "boot": 1}

    # 手工破坏：df 偏移、删词项、语料统计归零、doc_len 清零
    await db_conn.execute("UPDATE bm25_term_stats SET df = df + 5")
    await db_conn.execute("DELETE FROM bm25_term_stats WHERE term = 'boot'")
    await db_conn.execute("INSERT INTO bm25_term_stats (term, df) VALUES ('幽灵', 3)")
    await db_conn.execute("UPDATE bm25_corpus_stats SET n_docs = 999, total_len = 0 WHERE id = 1")
    await db_conn.execute("UPDATE child_chunks SET doc_len = 0")
    assert await _stats(db_conn) != expected

    await db_conn.execute("SELECT rebuild_bm25_stats()")
    assert await _stats(db_conn) == expected
    # 幂等：再次执行结果不变
    await db_conn.execute("SELECT rebuild_bm25_stats()")
    assert await _stats(db_conn) == expected


async def test_rebuild_strips_whitespace_terms_like_trigger(db_conn: psycopg.AsyncConnection) -> None:
    await db_conn.execute("DELETE FROM documents")
    await db_conn.execute("SELECT rebuild_bm25_stats()")

    # 绕过 BEFORE INSERT 触发器，模拟历史脏数据：tsv 含空格 / 换行 / 全角空格词项，doc_len 与统计均不正确
    await db_conn.execute("ALTER TABLE child_chunks DISABLE TRIGGER USER")
    await _insert_chunks(db_conn, ["'java':1 ' ':2,3 'x':4", "'java':1 '\u3000':2 '\n':3"])
    await db_conn.execute("ALTER TABLE child_chunks ENABLE TRIGGER USER")

    await db_conn.execute("SELECT rebuild_bm25_stats()")
    terms, corpus, doc_lens = await _stats(db_conn)
    assert doc_lens == [2, 1]
    assert corpus == (2, 3)
    assert terms == {"java": 2, "x": 1}
    cur = await db_conn.execute(
        "SELECT count(*) FROM child_chunks c, unnest(c.tsv) u WHERE u.lexeme ~ '^[\\s\\u00a0\\u3000]+$'"
    )
    assert (await cur.fetchone())[0] == 0

    # 与触发器路径一致：同样输入走触发器插入，得到相同的 tsv / doc_len / 统计
    await db_conn.execute("DELETE FROM documents")
    await _insert_chunks(db_conn, ["'java':1 ' ':2,3 'x':4", "'java':1 '\u3000':2 '\n':3"])
    assert await _stats(db_conn) == (terms, corpus, doc_lens)


# --------------------------------------------------------------------------- 夹具回滚隔离

_ISOLATION_KEY = "fixture-isolation-probe"


async def test_db_conn_rollback_isolation_writer(db_conn: psycopg.AsyncConnection) -> None:
    await db_conn.execute("INSERT INTO settings (key, value) VALUES (%s, '1'::jsonb)", (_ISOLATION_KEY,))
    cur = await db_conn.execute("SELECT count(*) FROM settings WHERE key = %s", (_ISOLATION_KEY,))
    assert (await cur.fetchone())[0] == 1


async def test_db_conn_rollback_isolation_reader(db_conn: psycopg.AsyncConnection) -> None:
    # 紧随其后的样例看不到上一个样例写入的数据
    cur = await db_conn.execute("SELECT count(*) FROM settings WHERE key = %s", (_ISOLATION_KEY,))
    assert (await cur.fetchone())[0] == 0


async def test_isolated_conn_and_rollback_scope(db_dsn: str) -> None:
    for i in range(3):  # 模拟 hypothesis 的多个样例：每次进入一个全新事务
        async with isolated_conn(db_dsn) as conn:
            cur = await conn.execute("SELECT count(*) FROM settings WHERE key = %s", (_ISOLATION_KEY,))
            assert (await cur.fetchone())[0] == 0
            await conn.execute("INSERT INTO settings (key, value) VALUES (%s, %s::jsonb)", (_ISOLATION_KEY, str(i)))
            async with rollback_scope(conn):
                await conn.execute("UPDATE settings SET value = '99'::jsonb WHERE key = %s", (_ISOLATION_KEY,))
            cur = await conn.execute("SELECT value FROM settings WHERE key = %s", (_ISOLATION_KEY,))
            assert (await cur.fetchone())[0] == i  # 保存点内的修改已回滚，外层写入仍可见


async def test_db_pool_registers_vector_and_is_usable(db_pool) -> None:
    async with db_pool.connection() as conn:
        cur = await conn.execute("SELECT '[1,2,3]'::vector")
        assert (await cur.fetchone())[0].to_list() == [1.0, 2.0, 3.0]
