"""入库前判重服务（需求 22.3、22.9、22.10、22.16，需求 15.4）。

判重顺序固定（见 design.md 5.3 "判重"）：

1. **规范化 URL 判重**（:meth:`Deduplicator.check_url`，抓取前调用）：
   - 同一次任务内已出现过的规范化 URL（已抓取或已在待抓取队列中）→ ``IN_TASK``，**不计入**丢弃统计；
   - 每日更新中等于库中任一 Document 的来源 URL，或首次构建中等于库中**每日更新批次** Document 的来源 URL
     → ``URL_EXISTS``，计入"重复"（已有 Document 保持不变）；
   - 首次构建重新执行时，库中同 URL 的"首次构建"批次 Document 不算重复（由入库时替换）。
2. **SHA-256 内容哈希判重**（:meth:`Deduplicator.check_content`）：哈希等于库中已有 Document 的内容哈希
   → ``CONTENT_HASH``，计入"重复"；首次构建重建时，来源 URL 相同的"首次构建"批次 Document 除外。
3. **SimHash 近似判重**（同上，哈希未命中后执行）：库内 ``bit_count(simhash # $1) <= $2`` 查询，``$2`` 为相似度阈值换算的
   最大汉明距离（:func:`app.content.simhash.max_distance`）→ ``SIMHASH``，计入"重复"；同样适用首次构建重建例外。

"同一次任务中先前已入库的页面"在入库后即位于 ``documents`` 表，因此库内查询已覆盖，无需另行维护内存集合。

相似度阈值由调用方从设置（``CleaningSettings.similarity_threshold``）读取；每次 :meth:`check_content` 可传入
``threshold`` 覆盖构造时的值，使设置保存之后开始处理的页面使用新阈值（需求 22.16）。

哈希 / 指纹计算或库内查询出错时抛 :class:`DedupError`；调用方应把该页面按 ``FailureStep.CLEAN`` 计入"解析失败"
（需求 22.15）。异常消息不含 DSN / 密码。
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

import psycopg

from app.content.cleaner import content_hash as compute_content_hash
from app.content.simhash import (
    DEFAULT_THRESHOLD,
    FINGERPRINT_BITS,
    compute_simhash,
    max_distance,
    to_bit_string,
)
from app.crawl.adapters.base import CrawlMode
from app.db.kb_repo import INITIAL_BATCH
from app.settings.schema import CleaningSettings

__all__ = [
    "DUPLICATE_CATEGORY",
    "DedupError",
    "DedupKind",
    "DedupResult",
    "Deduplicator",
    "Fingerprint",
    "ThresholdLike",
    "fingerprint",
]

DUPLICATE_CATEGORY = "重复"
"""计入丢弃统计时的类别（需求 22.3、22.9、22.10）。"""

ThresholdLike = Decimal | str | float | int


class DedupKind(StrEnum):
    """判重结果类别。"""

    UNIQUE = "unique"  # 未命中任何判重，可继续处理
    IN_TASK = "in_task"  # 同一次任务内已出现过该规范化 URL，不计入丢弃统计
    URL_EXISTS = "url_exists"  # 来源 URL 与库中已有 Document 相同
    CONTENT_HASH = "content_hash"  # SHA-256 内容哈希与库中已有 Document 相同
    SIMHASH = "simhash"  # SimHash 相似度大于或等于阈值


_COUNTED_KINDS = frozenset({DedupKind.URL_EXISTS, DedupKind.CONTENT_HASH, DedupKind.SIMHASH})


@dataclass(frozen=True, slots=True)
class DedupResult:
    """统一的判重结果。

    - ``kind``：见 :class:`DedupKind`；
    - ``reason``：中文原因（供执行轨迹与丢弃记录使用）；
    - ``matched_url``：命中的已有 Document 来源 URL（``IN_TASK`` 时为该 URL 本身；``UNIQUE`` 为 None）。
    """

    kind: DedupKind
    reason: str
    matched_url: str | None = None

    @property
    def is_duplicate(self) -> bool:
        """是否应跳过该页面（除 ``UNIQUE`` 外均为 True）。"""
        return self.kind is not DedupKind.UNIQUE

    @property
    def counted(self) -> bool:
        """是否计入丢弃统计（"重复"）；同次任务内的重复 URL 不计入。"""
        return self.kind in _COUNTED_KINDS

    @property
    def category(self) -> str | None:
        """计入丢弃统计时的类别，不计入时为 None。"""
        return DUPLICATE_CATEGORY if self.counted else None


_UNIQUE = DedupResult(DedupKind.UNIQUE, "未发现重复")


class DedupError(RuntimeError):
    """内容哈希 / SimHash 计算或库内查询失败（需求 22.15）；调用方应计入"解析失败"。"""


@dataclass(frozen=True, slots=True)
class Fingerprint:
    """规范化 Markdown 正文的内容哈希（SHA-256 十六进制）与 64 位 SimHash（无符号整数）。"""

    content_hash: str
    simhash: int


def fingerprint(markdown: str) -> Fingerprint:
    """计算规范化 Markdown 正文的内容哈希与 SimHash；入库时可复用同一结果。"""
    return Fingerprint(compute_content_hash(markdown), compute_simhash(markdown))


class Deduplicator:
    """一次任务（首次构建或每日更新）使用的判重器：持有任务内已见 URL 集合。

    :param conn: 数据库连接（只做只读查询）。
    :param mode: 抓取场景；``INITIAL_BUILD`` 启用"同 URL 首次构建批次文档"例外。
    :param threshold: 相似度阈值（0.50–1.00，最多两位小数），默认 0.90；非法值构造时抛 ``ValueError``。
    """

    def __init__(
        self,
        conn: psycopg.AsyncConnection,
        *,
        mode: CrawlMode,
        threshold: ThresholdLike = DEFAULT_THRESHOLD,
        seen_urls: Iterable[str] = (),
    ) -> None:
        max_distance(threshold)  # 提前校验
        self._conn = conn
        self._mode = CrawlMode(mode)
        self._threshold = threshold
        self._seen: set[str] = set(seen_urls)

    @classmethod
    def from_settings(
        cls, conn: psycopg.AsyncConnection, cleaning: CleaningSettings, *, mode: CrawlMode
    ) -> Deduplicator:
        """相似度阈值取自设置 ``cleaning.similarity_threshold``。"""
        return cls(conn, mode=mode, threshold=cleaning.similarity_threshold)

    @property
    def rebuild(self) -> bool:
        """是否为首次构建（启用同 URL 首次构建批次文档的例外）。"""
        return self._mode is CrawlMode.INITIAL_BUILD

    @property
    def seen_urls(self) -> frozenset[str]:
        return frozenset(self._seen)

    # ------------------------------------------------------------------ URL

    async def check_url(self, normalized_url: str) -> DedupResult:
        """规范化 URL 判重（抓取前）。非重复的 URL 与命中库内重复的 URL 都会登记为"本任务已见"。"""
        if normalized_url in self._seen:
            return DedupResult(DedupKind.IN_TASK, "同一任务内已处理该 URL", normalized_url)
        self._seen.add(normalized_url)
        try:
            if self.rebuild:
                cur = await self._conn.execute(
                    "SELECT source_url FROM documents WHERE source_url = %s AND ingest_batch <> %s LIMIT 1",
                    (normalized_url, INITIAL_BATCH),
                )
            else:
                cur = await self._conn.execute(
                    "SELECT source_url FROM documents WHERE source_url = %s LIMIT 1", (normalized_url,)
                )
            row = await cur.fetchone()
        except Exception as exc:  # noqa: BLE001
            raise DedupError(f"URL 判重查询失败：{type(exc).__name__}") from exc
        if row is None:
            return _UNIQUE
        return DedupResult(DedupKind.URL_EXISTS, "来源 URL 与知识库中已有文档相同", row[0])

    # ------------------------------------------------------------------ 内容

    async def check_content(
        self,
        normalized_url: str,
        markdown: str,
        *,
        threshold: ThresholdLike | None = None,
        fp: Fingerprint | None = None,
    ) -> DedupResult:
        """内容判重：先 SHA-256 哈希，再 SimHash 近似判重。

        :param normalized_url: 当前页面的规范化 URL（用于首次构建重建例外）。
        :param threshold: 覆盖构造时的相似度阈值（读取最新设置时使用）。
        :param fp: 已计算好的指纹；为 None 时由 ``markdown`` 计算。
        :raises DedupError: 指纹计算或查询失败。
        :raises ValueError: ``threshold`` 非法（调用方编程错误，不包装）。
        """
        max_dist = max_distance(self._threshold if threshold is None else threshold)
        try:
            fp = fp or fingerprint(markdown)
            hash_row = await self._find_by_hash(normalized_url, fp.content_hash)
            if hash_row is not None:
                return DedupResult(DedupKind.CONTENT_HASH, "内容哈希与知识库中已有文档相同", hash_row)
            sim_row = await self._find_by_simhash(normalized_url, fp.simhash, max_dist)
        except Exception as exc:  # noqa: BLE001 - 需求 22.15：哈希 / 相似度计算失败统一包装
            raise DedupError(f"内容判重失败：{type(exc).__name__}") from exc
        if sim_row is None:
            return _UNIQUE
        matched_url, dist = sim_row
        sim = 1 - dist / FINGERPRINT_BITS
        return DedupResult(
            DedupKind.SIMHASH,
            f"与知识库中已有文档相似度 {sim:.2f}，达到或超过阈值",
            matched_url,
        )

    async def check(
        self,
        normalized_url: str,
        markdown: str,
        *,
        threshold: ThresholdLike | None = None,
    ) -> DedupResult:
        """按固定顺序执行 URL → 内容哈希 → SimHash 判重，返回第一个命中的结果。"""
        result = await self.check_url(normalized_url)
        if result.is_duplicate:
            return result
        return await self.check_content(normalized_url, markdown, threshold=threshold)

    # ------------------------------------------------------------------ 查询

    async def _find_by_hash(self, url: str, content_hash: str) -> str | None:
        cur = await self._conn.execute(
            "SELECT source_url FROM documents WHERE content_hash = %s"
            " AND NOT (%s::boolean AND ingest_batch = %s AND source_url = %s)"
            " ORDER BY created_at, source_url LIMIT 1",
            (content_hash, self.rebuild, INITIAL_BATCH, url),
        )
        row = await cur.fetchone()
        return None if row is None else row[0]

    async def _find_by_simhash(self, url: str, fp: int, max_dist: int) -> tuple[str, int] | None:
        cur = await self._conn.execute(
            "SELECT source_url, bit_count(simhash # %(fp)s::bit(64)) AS dist FROM documents"
            " WHERE bit_count(simhash # %(fp)s::bit(64)) <= %(max)s"
            " AND NOT (%(rebuild)s::boolean AND ingest_batch = %(batch)s AND source_url = %(url)s)"
            " ORDER BY dist, source_url LIMIT 1",
            {
                "fp": to_bit_string(fp),
                "max": max_dist,
                "rebuild": self.rebuild,
                "batch": INITIAL_BATCH,
                "url": url,
            },
        )
        row = await cur.fetchone()
        return None if row is None else (row[0], int(row[1]))
