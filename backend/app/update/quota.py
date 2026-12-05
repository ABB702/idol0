"""每日更新的主题配额闸门（需求 14.5–14.7、14.9、15.5）。

- 配额固定：``QUOTAS[topic] = (页面配额, chunk 配额)``；chunk 指 Child_Chunk 数量。
- 已用量由数据库按 ``documents.ingest_batch = 当日`` 统计（含同日先前运行已入库的部分），
  因此未用配额不转移、不累计，日期更换后自然恢复为固定值；首次构建批次不计入。
- 配额按文章标签所属主题检查，主题的处理顺序与之无关。
- ``check_pages`` / ``check_chunks`` 为纯函数；``QuotaGate`` 在内存中维护各主题已用量，
  只有 ``commit`` 才改变已用量（被丢弃、过滤失败或超出配额的文章不调用 ``commit``）。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Literal

import psycopg

__all__ = [
    "QUOTAS",
    "TOPICS",
    "QuotaUsage",
    "QuotaDecision",
    "check_pages",
    "check_chunks",
    "QuotaGate",
    "load_used",
]

# 主题 -> (每日页面配额, 每日 chunk 配额)；按处理优先级排列。
QUOTAS: dict[str, tuple[int, int]] = {
    "ai": (20, 200),
    "音视频": (5, 50),
    "java后端": (5, 50),
    "前端": (5, 50),
}
TOPICS: tuple[str, ...] = tuple(QUOTAS)

QuotaDecision = Literal["ok", "pages_exceeded", "chunks_exceeded"]


@dataclass(frozen=True)
class QuotaUsage:
    """某主题当日已入库的 Document 数与 Child_Chunk 数。"""

    pages: int = 0
    chunks: int = 0


def _quota_of(topic: str) -> tuple[int, int]:
    try:
        return QUOTAS[topic]
    except KeyError:
        raise ValueError(f"未知主题: {topic!r}") from None


def check_pages(topic: str, used_docs: int) -> bool:
    """页面配额检查：当日该主题已入库页数小于页面配额时允许再入库 1 篇。"""
    return used_docs < _quota_of(topic)[0]


def check_chunks(topic: str, used_chunks: int, new_chunks: int) -> bool:
    """chunk 配额检查：已用 chunk 数加本篇 chunk 数不超过 chunk 配额时允许入库。"""
    return used_chunks + new_chunks <= _quota_of(topic)[1]


class QuotaGate:
    """各主题当日已用量的内存视图与闸门判定。

    ``used`` 来自 ``load_used``；缺失的主题按 0 处理。
    """

    def __init__(self, used: Mapping[str, QuotaUsage] | None = None) -> None:
        self._used: dict[str, QuotaUsage] = {t: QuotaUsage() for t in QUOTAS}
        for topic, usage in (used or {}).items():
            _quota_of(topic)
            if usage.pages < 0 or usage.chunks < 0:
                raise ValueError(f"已用量不能为负: {topic!r} {usage}")
            self._used[topic] = usage

    def used(self, topic: str) -> QuotaUsage:
        _quota_of(topic)
        return self._used[topic]

    def snapshot(self) -> dict[str, QuotaUsage]:
        return dict(self._used)

    def check_pages(self, topic: str) -> bool:
        return check_pages(topic, self.used(topic).pages)

    def check_chunks(self, topic: str, new_chunks: int) -> bool:
        if new_chunks < 0:
            raise ValueError("new_chunks 不能为负")
        return check_chunks(topic, self.used(topic).chunks, new_chunks)

    def decide(self, topic: str, new_chunks: int) -> QuotaDecision:
        """先查页面配额，再查 chunk 配额；不改变已用量。"""
        if not self.check_pages(topic):
            return "pages_exceeded"
        if not self.check_chunks(topic, new_chunks):
            return "chunks_exceeded"
        return "ok"

    def commit(self, topic: str, new_chunks: int) -> None:
        """一篇文章成功入库后累加已用量（仅在 ``decide`` 为 ``ok`` 时允许）。"""
        decision = self.decide(topic, new_chunks)
        if decision != "ok":
            raise ValueError(f"主题 {topic!r} 配额不允许入库: {decision}")
        u = self._used[topic]
        self._used[topic] = QuotaUsage(u.pages + 1, u.chunks + new_chunks)

    def topic_finished(self, topic: str) -> bool:
        """主题结束条件之一：页面配额已满，或 chunk 配额剩余为 0。"""
        pages_quota, chunks_quota = _quota_of(topic)
        u = self._used[topic]
        return u.pages >= pages_quota or u.chunks >= chunks_quota


_USED_SQL = """
SELECT d.topic, count(DISTINCT d.id), count(c.id)
  FROM documents d
  LEFT JOIN child_chunks c ON c.document_id = d.id
 WHERE d.ingest_batch = %s
 GROUP BY d.topic
"""


async def load_used(conn: psycopg.AsyncConnection, day: date) -> dict[str, QuotaUsage]:
    """按 ``ingest_batch = day`` 统计各主题当日已入库的 Document 数与 Child_Chunk 数。

    四个主题始终都有条目（无数据为 0）；``day`` 为后端按本地时区计算的自然日。
    """
    cur = await conn.execute(_USED_SQL, (day.isoformat(),))  # type: ignore[arg-type]
    used: dict[str, QuotaUsage] = {t: QuotaUsage() for t in QUOTAS}
    for topic, n_docs, n_child in await cur.fetchall():
        if topic in used:
            used[topic] = QuotaUsage(int(n_docs), int(n_child))
    return used
