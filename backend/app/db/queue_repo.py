"""首次构建的持久化队列与站点进度（任务 12.25；需求 12.6、12.8、12.11、12.12）。

- ``crawl_queue``：每个规范化 URL 在一次运行内至多一行（``UNIQUE (run_id, url)``），状态
  ``pending → processing → done | failed | discarded``；恢复时 ``processing`` 重置为 ``pending``
  （关闭时处理中断的页面没有任何部分写入，恢复后重新抓取，需求 12.8）。
- ``build_sites``：每个入口站点一行，记录状态、已抓取页面数、已入库 Document 数、Child_Chunk 数与失败数；
  已抓取页面数在恢复后继续累计。
- 取下一个待处理项：同一站点内按链接深度升序、再按入队顺序（广度优先）。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final, Optional

import psycopg

__all__ = [
    "QueueItem",
    "SiteProgress",
    "ITEM_STATUSES",
    "SITE_STATUSES",
    "bump_site",
    "clear_run_queue",
    "enqueue",
    "ensure_sites",
    "finish_item",
    "list_sites",
    "next_pending",
    "pending_count",
    "reset_processing",
    "set_site_status",
]

ITEM_STATUSES: Final = ("pending", "processing", "done", "failed", "discarded")
SITE_STATUSES: Final = ("pending", "running", "done", "build_failed")


@dataclass(frozen=True, slots=True)
class QueueItem:
    id: int
    run_id: str
    site_key: str
    url: str
    depth: int


@dataclass(frozen=True, slots=True)
class SiteProgress:
    site_key: str
    entry_url: str
    status: str
    pages_fetched: int
    docs_ingested: int
    child_chunks: int
    failed_count: int
    failure_reason: Optional[str]


def _clean(text: str) -> str:
    return text.replace("\x00", "\ufffd")


async def ensure_sites(
    conn: psycopg.AsyncConnection, run_id: str, sites: Sequence[tuple[str, str]]
) -> None:
    """为每个 ``(site_key, entry_url)`` 创建站点进度行并把入口 URL 入队（深度 0）；已存在的不改动（幂等）。"""
    async with conn.transaction():
        for site_key, entry_url in sites:
            await conn.execute(
                "INSERT INTO build_sites (run_id, site_key, entry_url) VALUES (%s::uuid, %s, %s)"
                " ON CONFLICT (run_id, site_key) DO NOTHING",
                (run_id, site_key, entry_url),
            )
            await conn.execute(
                "INSERT INTO crawl_queue (run_id, site_key, url, depth) VALUES (%s::uuid, %s, %s, 0)"
                " ON CONFLICT (run_id, url) DO NOTHING",
                (run_id, site_key, entry_url),
            )


async def reset_processing(conn: psycopg.AsyncConnection, run_id: str) -> int:
    """恢复场景：把 ``processing`` 的项重置为 ``pending``，返回重置条数。"""
    cur = await conn.execute(
        "UPDATE crawl_queue SET status = 'pending' WHERE run_id = %s::uuid AND status = 'processing'", (run_id,)
    )
    return cur.rowcount


async def next_pending(conn: psycopg.AsyncConnection, run_id: str, site_key: str) -> Optional[QueueItem]:
    """取该站点下一个待处理项（深度升序、入队顺序）并置为 ``processing``；没有则返回 ``None``。"""
    cur = await conn.execute(
        "UPDATE crawl_queue SET status = 'processing' WHERE id = ("
        "  SELECT id FROM crawl_queue WHERE run_id = %s::uuid AND site_key = %s AND status = 'pending'"
        "  ORDER BY depth, id LIMIT 1 FOR UPDATE SKIP LOCKED)"
        " RETURNING id, run_id::text, site_key, url, depth",
        (run_id, site_key),
    )
    row = await cur.fetchone()
    return QueueItem(*row) if row else None


async def finish_item(
    conn: psycopg.AsyncConnection, item_id: int, status: str, error: Optional[str] = None
) -> None:
    if status not in ("done", "failed", "discarded"):
        raise ValueError(f"队列项终态取值非法：{status!r}")
    await conn.execute(
        "UPDATE crawl_queue SET status = %s, error = %s, processed_at = now() WHERE id = %s",
        (status, _clean(error) if error else None, item_id),
    )


async def enqueue(
    conn: psycopg.AsyncConnection, run_id: str, site_key: str, urls: Iterable[str], depth: int
) -> int:
    """把新链接入队（同一运行内每个规范化 URL 至多一行）；返回实际新增条数。"""
    inserted = 0
    async with conn.transaction():
        for url in urls:
            cur = await conn.execute(
                "INSERT INTO crawl_queue (run_id, site_key, url, depth) VALUES (%s::uuid, %s, %s, %s)"
                " ON CONFLICT (run_id, url) DO NOTHING",
                (run_id, site_key, url, depth),
            )
            inserted += cur.rowcount
    return inserted


async def pending_count(conn: psycopg.AsyncConnection, run_id: str, site_key: str) -> int:
    cur = await conn.execute(
        "SELECT count(*) FROM crawl_queue WHERE run_id = %s::uuid AND site_key = %s AND status IN ('pending','processing')",
        (run_id, site_key),
    )
    return (await cur.fetchone())[0]


async def bump_site(
    conn: psycopg.AsyncConnection,
    run_id: str,
    site_key: str,
    *,
    pages: int = 0,
    docs: int = 0,
    chunks: int = 0,
    failed: int = 0,
) -> None:
    await conn.execute(
        "UPDATE build_sites SET pages_fetched = pages_fetched + %s, docs_ingested = docs_ingested + %s,"
        " child_chunks = child_chunks + %s, failed_count = failed_count + %s"
        " WHERE run_id = %s::uuid AND site_key = %s",
        (pages, docs, chunks, failed, run_id, site_key),
    )


async def set_site_status(
    conn: psycopg.AsyncConnection,
    run_id: str,
    site_key: str,
    status: str,
    failure_reason: Optional[str] = None,
) -> None:
    if status not in SITE_STATUSES:
        raise ValueError(f"站点状态取值非法：{status!r}")
    await conn.execute(
        "UPDATE build_sites SET status = %s, failure_reason = COALESCE(%s, failure_reason)"
        " WHERE run_id = %s::uuid AND site_key = %s",
        (status, _clean(failure_reason) if failure_reason else None, run_id, site_key),
    )


async def list_sites(conn: psycopg.AsyncConnection, run_id: str) -> list[SiteProgress]:
    cur = await conn.execute(
        "SELECT site_key, entry_url, status, pages_fetched, docs_ingested, child_chunks, failed_count, failure_reason"
        " FROM build_sites WHERE run_id = %s::uuid ORDER BY site_key",
        (run_id,),
    )
    return [SiteProgress(*row) for row in await cur.fetchall()]


async def clear_run_queue(conn: psycopg.AsyncConnection, run_id: str) -> None:
    """删除一次运行的队列与站点进度（"重新执行首次构建"清除进度时使用；运行记录本身保留）。"""
    async with conn.transaction():
        await conn.execute("DELETE FROM crawl_queue WHERE run_id = %s::uuid", (run_id,))
        await conn.execute("DELETE FROM build_sites WHERE run_id = %s::uuid", (run_id,))
