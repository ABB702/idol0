"""入库前判重服务（app.content.dedup）的集成测试：真实 PostgreSQL 测试库，样例结束自动回滚。

覆盖：URL 重复、内容哈希重复、SimHash 近似重复、阈值边界、首次构建重建时的同 URL 例外、判重顺序与错误处理。

**Validates: Requirements 22.3, 22.9, 22.10**
"""
from __future__ import annotations

import hashlib
from decimal import Decimal

import psycopg
import pytest

from app.content.dedup import (
    DUPLICATE_CATEGORY,
    DedupError,
    DedupKind,
    Deduplicator,
    Fingerprint,
    fingerprint,
)
from app.content.simhash import hamming_distance, max_distance, to_bit_string
from app.crawl.adapters.base import CrawlMode
from app.db.kb_repo import INITIAL_BATCH
from app.settings.schema import CleaningSettings
from tests.integration.db_support import isolated_conn, rollback_scope

DAILY_BATCH = "2025-01-02"
BASE_FP = 0x0F0F_F0F0_1234_ABCD  # 任意固定的 64 位指纹
URL_A = "https://example.com/a"
URL_B = "https://example.com/b"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _flip(fp: int, distance: int) -> int:
    """翻转低 ``distance`` 位，得到与 ``fp`` 汉明距离恰为 ``distance`` 的指纹。"""
    return fp ^ ((1 << distance) - 1)


async def _insert(
    conn: psycopg.AsyncConnection,
    url: str,
    *,
    batch: str = DAILY_BATCH,
    content_hash: str | None = None,
    simhash: int = BASE_FP,
) -> None:
    await conn.execute(
        "INSERT INTO documents (source_url, source_site, crawled_at, topic, ingest_batch,"
        " content_hash, simhash, markdown)"
        " VALUES (%s, 'example.com', now(), 'ai', %s, %s, %s::bit(64), 'md')",
        (url, batch, content_hash or _sha(url), to_bit_string(simhash)),
    )


def _dedup(conn: psycopg.AsyncConnection, mode: CrawlMode = CrawlMode.DAILY_UPDATE, **kw) -> Deduplicator:
    return Deduplicator(conn, mode=mode, **kw)


def _fp(simhash: int, tag: str = "query") -> Fingerprint:
    """内容哈希与库中任何文档都不同、SimHash 可控的指纹。"""
    return Fingerprint(_sha(f"fresh-{tag}"), simhash)


# ---------------------------------------------------------------------- URL 判重


async def test_url_in_db_is_counted_duplicate(db_conn: psycopg.AsyncConnection) -> None:
    await _insert(db_conn, URL_A)
    res = await _dedup(db_conn).check_url(URL_A)
    assert res.kind is DedupKind.URL_EXISTS
    assert (res.counted, res.is_duplicate, res.category) == (True, True, DUPLICATE_CATEGORY)
    assert res.matched_url == URL_A and res.reason


async def test_new_url_is_unique(db_conn: psycopg.AsyncConnection) -> None:
    await _insert(db_conn, URL_A)
    res = await _dedup(db_conn).check_url(URL_B)
    assert res.kind is DedupKind.UNIQUE
    assert (res.counted, res.is_duplicate, res.category, res.matched_url) == (False, False, None, None)


async def test_same_url_twice_in_task_is_not_counted(db_conn: psycopg.AsyncConnection) -> None:
    dd = _dedup(db_conn)
    assert (await dd.check_url(URL_B)).kind is DedupKind.UNIQUE
    again = await dd.check_url(URL_B)
    assert again.kind is DedupKind.IN_TASK
    assert (again.is_duplicate, again.counted, again.category) == (True, False, None)
    assert again.matched_url == URL_B
    assert URL_B in dd.seen_urls


async def test_url_hit_in_db_is_registered_as_seen(db_conn: psycopg.AsyncConnection) -> None:
    """库内重复的 URL 第二次出现时按"同任务重复"处理，不重复计入丢弃统计。"""
    await _insert(db_conn, URL_A)
    dd = _dedup(db_conn)
    assert (await dd.check_url(URL_A)).kind is DedupKind.URL_EXISTS
    assert (await dd.check_url(URL_A)).kind is DedupKind.IN_TASK


async def test_preseeded_urls_are_in_task(db_conn: psycopg.AsyncConnection) -> None:
    res = await _dedup(db_conn, seen_urls=[URL_A]).check_url(URL_A)
    assert res.kind is DedupKind.IN_TASK and res.counted is False


# ---------------------------------------------------------------------- 内容哈希判重


async def test_content_hash_duplicate_matches_other_url(db_conn: psycopg.AsyncConnection) -> None:
    md = "# 标题\n\n这是一篇用于判重的正文。"
    fp = fingerprint(md)
    # 库中文档仅哈希相同、SimHash 相距很远，确保命中的是哈希判重
    await _insert(db_conn, URL_A, content_hash=fp.content_hash, simhash=fp.simhash ^ ((1 << 40) - 1))
    res = await _dedup(db_conn).check_content(URL_B, md)
    assert res.kind is DedupKind.CONTENT_HASH
    assert (res.counted, res.category, res.matched_url) == (True, DUPLICATE_CATEGORY, URL_A)


async def test_different_content_is_unique(db_conn: psycopg.AsyncConnection) -> None:
    await _insert(db_conn, URL_A, simhash=BASE_FP)
    res = await _dedup(db_conn).check_content(URL_B, "完全不同", fp=_fp(_flip(BASE_FP, 40)))
    assert res.kind is DedupKind.UNIQUE and res.matched_url is None


async def test_hash_match_takes_precedence_over_simhash(db_conn: psycopg.AsyncConnection) -> None:
    same = _sha("same-hash")
    await _insert(db_conn, URL_A, content_hash=same, simhash=BASE_FP)
    res = await _dedup(db_conn).check_content(URL_B, "x", fp=Fingerprint(same, BASE_FP))
    assert res.kind is DedupKind.CONTENT_HASH


# ---------------------------------------------------------------------- SimHash 近似判重


async def test_near_duplicate_markdown_is_simhash_duplicate(db_conn: psycopg.AsyncConnection) -> None:
    base = "\n".join(f"第{i}段：知识库检索增强生成的基本原理与工程实践，包含切块、向量化与重排序。" for i in range(40))
    variant = base + "\n补充一句。"
    fp_base, fp_var = fingerprint(base), fingerprint(variant)
    assert fp_base.content_hash != fp_var.content_hash
    assert hamming_distance(fp_base.simhash, fp_var.simhash) <= max_distance(Decimal("0.90"))
    await _insert(db_conn, URL_A, content_hash=fp_base.content_hash, simhash=fp_base.simhash)
    res = await _dedup(db_conn).check_content(URL_B, variant)
    assert res.kind is DedupKind.SIMHASH
    assert (res.counted, res.category, res.matched_url) == (True, DUPLICATE_CATEGORY, URL_A)


@pytest.mark.parametrize(
    "threshold",
    ["0.50", "0.75", "0.90", "0.95", "0.98", "0.99", "1.00", Decimal("0.90"), 0.9],
)
async def test_threshold_boundary(db_conn: psycopg.AsyncConnection, threshold) -> None:
    """距离等于最大汉明距离 → 重复；超出 1 位 → 不重复（含 1.00 时仅完全一致才算）。"""
    limit = max_distance(threshold)
    await _insert(db_conn, URL_A, simhash=BASE_FP)
    dd = _dedup(db_conn)

    hit = await dd.check_content(URL_B, "x", threshold=threshold, fp=_fp(_flip(BASE_FP, limit), "hit"))
    assert hit.kind is DedupKind.SIMHASH and hit.matched_url == URL_A
    assert f"{1 - limit / 64:.2f}" in hit.reason

    miss = await dd.check_content(URL_B, "x", threshold=threshold, fp=_fp(_flip(BASE_FP, limit + 1), "miss"))
    assert miss.kind is DedupKind.UNIQUE


async def test_default_threshold_is_090(db_conn: psycopg.AsyncConnection) -> None:
    await _insert(db_conn, URL_A, simhash=BASE_FP)
    dd = _dedup(db_conn)
    assert max_distance(Decimal("0.90")) == 6
    assert (await dd.check_content(URL_B, "x", fp=_fp(_flip(BASE_FP, 6)))).kind is DedupKind.SIMHASH
    assert (await dd.check_content(URL_B, "x", fp=_fp(_flip(BASE_FP, 7)))).kind is DedupKind.UNIQUE


async def test_constructor_threshold_and_per_call_override(db_conn: psycopg.AsyncConnection) -> None:
    await _insert(db_conn, URL_A, simhash=BASE_FP)
    probe = _fp(_flip(BASE_FP, 10))  # 相似度 1 - 10/64 ≈ 0.84
    strict = _dedup(db_conn, threshold="0.90")
    assert (await strict.check_content(URL_B, "x", fp=probe)).kind is DedupKind.UNIQUE
    # 单次调用覆盖：阈值调低到 0.80 后命中
    assert (await strict.check_content(URL_B, "x", threshold="0.80", fp=probe)).kind is DedupKind.SIMHASH
    # 覆盖不改变构造时的阈值
    assert (await strict.check_content(URL_B, "x", fp=probe)).kind is DedupKind.UNIQUE
    loose = _dedup(db_conn, threshold="0.80")
    assert (await loose.check_content(URL_B, "x", fp=probe)).kind is DedupKind.SIMHASH


async def test_from_settings_reads_similarity_threshold(db_conn: psycopg.AsyncConnection) -> None:
    await _insert(db_conn, URL_A, simhash=BASE_FP)
    probe = _fp(_flip(BASE_FP, 10))
    loose = Deduplicator.from_settings(
        db_conn, CleaningSettings(similarity_threshold=0.80), mode=CrawlMode.DAILY_UPDATE
    )
    strict = Deduplicator.from_settings(
        db_conn, CleaningSettings(similarity_threshold=0.95), mode=CrawlMode.DAILY_UPDATE
    )
    assert (await loose.check_content(URL_B, "x", fp=probe)).kind is DedupKind.SIMHASH
    assert (await strict.check_content(URL_B, "x", fp=probe)).kind is DedupKind.UNIQUE


async def test_simhash_picks_closest_document(db_conn: psycopg.AsyncConnection) -> None:
    await _insert(db_conn, "https://example.com/far", simhash=_flip(BASE_FP, 5))
    await _insert(db_conn, "https://example.com/near", simhash=_flip(BASE_FP, 2))
    res = await _dedup(db_conn).check_content(URL_B, "x", fp=_fp(BASE_FP))
    assert res.kind is DedupKind.SIMHASH and res.matched_url == "https://example.com/near"


async def test_simhash_handles_high_bit_fingerprint(db_conn: psycopg.AsyncConnection) -> None:
    """最高位为 1 的指纹（有符号 bigint 下为负数）同样能正确比较。"""
    high = (1 << 63) | 0x1234
    await _insert(db_conn, URL_A, simhash=high)
    res = await _dedup(db_conn).check_content(URL_B, "x", fp=_fp(_flip(high, 3)))
    assert res.kind is DedupKind.SIMHASH and res.matched_url == URL_A


# ---------------------------------------------------------------------- 首次构建重建例外


async def test_rebuild_url_exception_for_initial_batch_doc(db_conn: psycopg.AsyncConnection) -> None:
    await _insert(db_conn, URL_A, batch=INITIAL_BATCH)
    res = await _dedup(db_conn, CrawlMode.INITIAL_BUILD).check_url(URL_A)
    assert res.kind is DedupKind.UNIQUE


async def test_rebuild_url_still_duplicate_for_daily_batch_doc(db_conn: psycopg.AsyncConnection) -> None:
    await _insert(db_conn, URL_A, batch=DAILY_BATCH)
    res = await _dedup(db_conn, CrawlMode.INITIAL_BUILD).check_url(URL_A)
    assert res.kind is DedupKind.URL_EXISTS and res.matched_url == URL_A


async def test_daily_update_has_no_initial_batch_exception(db_conn: psycopg.AsyncConnection) -> None:
    await _insert(db_conn, URL_A, batch=INITIAL_BATCH)
    res = await _dedup(db_conn, CrawlMode.DAILY_UPDATE).check_url(URL_A)
    assert res.kind is DedupKind.URL_EXISTS


async def test_rebuild_content_exception_same_url_initial_batch(db_conn: psycopg.AsyncConnection) -> None:
    """重建同 URL：库中首次构建批次文档的哈希 / SimHash 相同也不算重复（入库时被替换）。"""
    md = "首次构建重建时的同一页面正文。"
    fp = fingerprint(md)
    await _insert(db_conn, URL_A, batch=INITIAL_BATCH, content_hash=fp.content_hash, simhash=fp.simhash)
    rebuild = _dedup(db_conn, CrawlMode.INITIAL_BUILD)
    assert (await rebuild.check_content(URL_A, md)).kind is DedupKind.UNIQUE
    # 每日更新场景没有该例外：哈希命中
    daily = _dedup(db_conn, CrawlMode.DAILY_UPDATE)
    assert (await daily.check_content(URL_A, md)).kind is DedupKind.CONTENT_HASH


async def test_rebuild_content_exception_applies_to_simhash(db_conn: psycopg.AsyncConnection) -> None:
    await _insert(db_conn, URL_A, batch=INITIAL_BATCH, simhash=BASE_FP)
    probe = _fp(_flip(BASE_FP, 3))
    assert (await _dedup(db_conn, CrawlMode.INITIAL_BUILD).check_content(URL_A, "x", fp=probe)).kind is (
        DedupKind.UNIQUE
    )
    assert (await _dedup(db_conn, CrawlMode.DAILY_UPDATE).check_content(URL_A, "x", fp=probe)).kind is (
        DedupKind.SIMHASH
    )


async def test_rebuild_exception_limited_to_same_url_and_initial_batch(db_conn: psycopg.AsyncConnection) -> None:
    """例外只豁免"同 URL 且首次构建批次"的文档：其他 URL 的首次构建文档、同 URL 的每日批次文档仍判重复。"""
    same = _sha("shared-content")
    await _insert(db_conn, URL_A, batch=INITIAL_BATCH, content_hash=same, simhash=BASE_FP)
    rebuild = _dedup(db_conn, CrawlMode.INITIAL_BUILD)
    other_url = await rebuild.check_content(URL_B, "x", fp=Fingerprint(same, BASE_FP))
    assert other_url.kind is DedupKind.CONTENT_HASH and other_url.matched_url == URL_A

    await db_conn.execute("UPDATE documents SET ingest_batch = %s WHERE source_url = %s", (DAILY_BATCH, URL_A))
    same_url_daily = await rebuild.check_content(URL_A, "x", fp=Fingerprint(same, BASE_FP))
    assert same_url_daily.kind is DedupKind.CONTENT_HASH


async def test_rebuild_exception_does_not_hide_other_matching_doc(db_conn: psycopg.AsyncConnection) -> None:
    same = _sha("shared-content-2")
    await _insert(db_conn, URL_A, batch=INITIAL_BATCH, content_hash=same, simhash=BASE_FP)
    await _insert(db_conn, "https://example.com/c", batch=DAILY_BATCH, content_hash=same, simhash=BASE_FP)
    res = await _dedup(db_conn, CrawlMode.INITIAL_BUILD).check_content(URL_A, "x", fp=Fingerprint(same, BASE_FP))
    assert res.kind is DedupKind.CONTENT_HASH and res.matched_url == "https://example.com/c"


# ---------------------------------------------------------------------- 综合顺序 check()


async def test_check_order_url_then_hash_then_simhash(db_conn: psycopg.AsyncConnection) -> None:
    md = "顺序判重的正文内容。"
    fp = fingerprint(md)
    await _insert(db_conn, URL_A, content_hash=fp.content_hash, simhash=fp.simhash)

    # URL 与内容均相同 → 先命中 URL
    assert (await _dedup(db_conn).check(URL_A, md)).kind is DedupKind.URL_EXISTS
    # 不同 URL、相同内容 → 内容哈希（而不是 SimHash）
    assert (await _dedup(db_conn).check(URL_B, md)).kind is DedupKind.CONTENT_HASH


async def test_check_short_circuits_on_in_task_url(db_conn: psycopg.AsyncConnection) -> None:
    dd = _dedup(db_conn)
    assert (await dd.check(URL_B, "第一次出现的正文")).kind is DedupKind.UNIQUE
    res = await dd.check(URL_B, "第一次出现的正文")
    assert res.kind is DedupKind.IN_TASK and res.counted is False


async def test_check_passes_threshold_override(db_conn: psycopg.AsyncConnection) -> None:
    await _insert(db_conn, URL_A, simhash=fingerprint("基准文本，用于阈值覆盖").simhash)
    dd = _dedup(db_conn, threshold="1.00")
    # 完全相同的内容在任何阈值下都是重复（哈希不同时靠 SimHash 距离 0）
    res = await dd.check(URL_B, "基准文本，用于阈值覆盖", threshold="0.50")
    assert res.kind is DedupKind.SIMHASH


async def test_rollback_scope_leaves_no_documents(db_conn: psycopg.AsyncConnection) -> None:
    async with rollback_scope(db_conn):
        await _insert(db_conn, URL_A)
        assert (await _dedup(db_conn).check_url(URL_A)).kind is DedupKind.URL_EXISTS
    assert (await _dedup(db_conn).check_url(URL_A)).kind is DedupKind.UNIQUE


# ---------------------------------------------------------------------- 错误处理


@pytest.mark.parametrize("bad", [True, "0.49", "1.01", "0.905", "abc", float("nan")])
async def test_invalid_threshold_raises_value_error(db_conn: psycopg.AsyncConnection, bad) -> None:
    with pytest.raises(ValueError):
        _dedup(db_conn, threshold=bad)
    dd = _dedup(db_conn)
    with pytest.raises(ValueError):
        await dd.check_content(URL_A, "x", threshold=bad)  # 不被包装为 DedupError


async def test_fingerprint_failure_wrapped_as_dedup_error(db_conn: psycopg.AsyncConnection) -> None:
    bad_fp = Fingerprint(_sha("x"), -1)  # 越界指纹，转 bit 串时失败
    with pytest.raises(DedupError) as ei:
        await _dedup(db_conn).check_content(URL_A, "x", fp=bad_fp)
    assert isinstance(ei.value.__cause__, ValueError)


async def test_query_failure_wrapped_as_dedup_error_without_secrets(db_dsn: str) -> None:
    async with isolated_conn(db_dsn) as conn:
        dd = _dedup(conn)
    # 连接已关闭：URL 与内容查询都应包装为 DedupError，消息不含 DSN
    for coro in (dd.check_url(URL_A), dd.check_content(URL_A, "x")):
        with pytest.raises(DedupError) as ei:
            await coro
        assert "password" not in str(ei.value).lower() and "postgresql://" not in str(ei.value)


def test_dedup_error_is_runtime_error() -> None:
    assert issubclass(DedupError, RuntimeError)
