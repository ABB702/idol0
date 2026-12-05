"""丢弃台账（需求 12.7、14.12、16.4、19.2、22.12）。

职责：

1. **失败步骤 → 丢弃类别映射**（需求 19.2、14.12、22.8、22.15）：抓取失败 → "抓取失败"；解析失败与清洗后正文过短 / 清洗出错
   → "解析失败"；内容过滤或主题分类失败 → "过滤失败"；切分 / 向量化 / 入库失败 → "入库失败"。
2. :class:`DiscardLedger`：把一次运行（首次构建或每日更新）中被丢弃的页面写入 ``discard_records``。
   每个页面在一次运行内**恰好计入 1 类**（先到先得）；同一任务内重复出现的 URL（含已入库后再次出现的）
   **不计入任何类别**（需求 22.12 / Property 34）。
3. 统计查询：按 12 类零填充的计数（供日报 / 首次构建报告使用）。

**URL 约定**：调用方传入的应为规范化 URL（``app.content.url_norm``）；台账不再做规范化。
无法规范化的非法 URL（需求 22.14）按原文记录。

**"robots 禁止"的处理**（数据库 CHECK 的 12 类中没有该类别）：

- 每日更新（需求 14.10）：被 robots.txt 禁止的 URL 计入 "抓取失败"，原因保留 "robots 禁止…"，照常写入 ``discard_records``；
- 首次构建（需求 12.5）：记录为 "robots 禁止"，它**不是丢弃类别**，不写入 ``discard_records``，也不计入 12 类计数
  与失败数（需求 12.7 的失败类别只有三类）。台账只在内存中保留这些 URL（:attr:`DiscardLedger.robots_denied`），
  调用方应把对应 ``crawl_queue`` 行置为 ``discarded`` 且 ``error`` 以 "robots 禁止" 开头；报告层通过
  :func:`count_robots_denied` 读取该数量，在首次构建报告中单独展示（不混入 12 类丢弃统计）。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Final, Optional

import psycopg

from app.crawl.adapters.base import (
    FETCH_FAILED_LABEL,
    ROBOTS_DENIED_LABEL,
    CrawlMode,
    FetchError,
)

__all__ = [
    "DISCARD_CATEGORIES",
    "DiscardLedger",
    "DiscardRecord",
    "DiscardResult",
    "FailureStep",
    "ROBOTS_DENIED_LABEL",
    "STEP_CATEGORY",
    "category_for_step",
    "count_by_category",
    "count_robots_denied",
    "fetch_category_counts",
    "list_discards",
]

# 与 discard_records.category 的 CHECK 约束一致（顺序同日报 discard_stats）
DISCARD_CATEGORIES: Final[tuple[str, ...]] = (
    "非白名单",
    "非主题",
    "营销广告",
    "引流课程",
    "面试刷题水文",
    "不符合收录类型",
    "重复",
    "超出配额",
    "过滤失败",
    "抓取失败",
    "解析失败",
    "入库失败",
)
_CATEGORY_SET: Final = frozenset(DISCARD_CATEGORIES)


class FailureStep(str, Enum):
    """处理单个页面时可能失败的步骤。"""

    FETCH = "fetch"  # 请求 / 抓取（含 URL 不合法、robots 禁止、超时）
    PARSE = "parse"  # 正文解析
    CLEAN = "clean"  # 清洗（含清洗后正文过短、哈希 / 相似度计算出错）
    FILTER = "filter"  # 内容过滤
    CLASSIFY = "classify"  # 主题分类
    CHUNK = "chunk"  # 切分
    EMBED = "embed"  # 向量化
    INGEST = "ingest"  # 写入知识库


STEP_CATEGORY: Final[Mapping[FailureStep, str]] = {
    FailureStep.FETCH: FETCH_FAILED_LABEL,
    FailureStep.PARSE: "解析失败",
    FailureStep.CLEAN: "解析失败",
    FailureStep.FILTER: "过滤失败",
    FailureStep.CLASSIFY: "过滤失败",
    FailureStep.CHUNK: "入库失败",
    FailureStep.EMBED: "入库失败",
    FailureStep.INGEST: "入库失败",
}


def category_for_step(step: FailureStep) -> str:
    """失败步骤对应的丢弃类别（需求 19.2）。"""
    return STEP_CATEGORY[FailureStep(step)]


def count_by_category(categories: Iterable[str]) -> dict[str, int]:
    """按 12 类计数；返回的字典固定包含全部 12 个键（无记录为 0），键顺序同 :data:`DISCARD_CATEGORIES`。"""
    counts = dict.fromkeys(DISCARD_CATEGORIES, 0)
    for category in categories:
        if category not in _CATEGORY_SET:
            raise ValueError(f"不是合法的丢弃类别：{category!r}")
        counts[category] += 1
    return counts


@dataclass(frozen=True, slots=True)
class DiscardResult:
    """一次记录的结果。

    - ``counted``：是否计入了丢弃统计（写入了 ``discard_records``）；
    - ``category``：该次请求对应的类别；首次构建的 robots 禁止为 ``"robots 禁止"``（不属于 12 类，``counted`` 为 False）；
    - ``duplicate``：该 URL 在本次运行内已出现过（已计入某类或已处理），本次不计入任何类别。
    """

    category: str
    counted: bool
    duplicate: bool = False


@dataclass(frozen=True, slots=True)
class DiscardRecord:
    """discard_records 的一行。"""

    run_id: str
    run_date: date
    url: str
    category: str
    reason: str
    topic: Optional[str]


def _clean(text: str) -> str:
    # PostgreSQL 的 text 不能存 NUL
    return text.replace("\x00", "\ufffd")


class DiscardLedger:
    """一次运行（``run_id``）的丢弃台账。

    同一 URL 在一次运行内只处理一次：已计入某类、已通过 :meth:`mark_processed` 标记为处理完成（如已入库）
    或已作为 robots 禁止记录的 URL，再次出现时 :meth:`record` 系列方法返回 ``duplicate=True`` 且不写入。
    运行恢复（断点续传）时用 :meth:`open` 从数据库载入已计入的 URL。
    """

    def __init__(
        self,
        conn: psycopg.AsyncConnection,
        run_id: str,
        run_date: date,
        mode: CrawlMode,
        *,
        seen: Iterable[str] = (),
    ) -> None:
        self._conn = conn
        self._run_id = run_id
        self._run_date = run_date
        self._mode = mode
        self._seen: set[str] = set(seen)
        self._robots_denied: list[str] = []

    @classmethod
    async def open(
        cls, conn: psycopg.AsyncConnection, run_id: str, run_date: date, mode: CrawlMode
    ) -> "DiscardLedger":
        """创建台账并载入该运行已有的 ``discard_records`` URL（用于恢复运行）。"""
        cur = await conn.execute("SELECT url FROM discard_records WHERE run_id = %s::uuid", (run_id,))
        return cls(conn, run_id, run_date, mode, seen=[row[0] for row in await cur.fetchall()])

    # ------------------------------------------------------------------ 状态

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def mode(self) -> CrawlMode:
        return self._mode

    @property
    def robots_denied(self) -> tuple[str, ...]:
        """首次构建中被 robots.txt 禁止的 URL（不属于 12 类，不写入 ``discard_records``）。"""
        return tuple(self._robots_denied)

    def is_seen(self, url: str) -> bool:
        return url in self._seen

    def mark_processed(self, url: str) -> bool:
        """标记 URL 已处理完成（如已入库），之后同一任务内再次出现不计入任何类别。

        返回 True 表示首次出现；False 表示此前已出现过。
        """
        if url in self._seen:
            return False
        self._seen.add(url)
        return True

    # ------------------------------------------------------------------ 记录

    async def record(
        self, url: str, category: str, reason: str, *, topic: Optional[str] = None
    ) -> DiscardResult:
        """把 URL 计入 ``category``（必须是 12 类之一）。同一运行内已出现过的 URL 不再计入。"""
        if category not in _CATEGORY_SET:
            raise ValueError(f"不是合法的丢弃类别：{category!r}")
        if url in self._seen:
            return DiscardResult(category, counted=False, duplicate=True)
        cur = await self._conn.execute(
            "INSERT INTO discard_records (run_id, run_date, url, category, reason, topic)"
            " VALUES (%s::uuid, %s, %s, %s, %s, %s)"
            " ON CONFLICT (run_id, url) DO NOTHING RETURNING id",
            (self._run_id, self._run_date, _clean(url), category, _clean(reason.strip()) or category, topic),
        )
        inserted = await cur.fetchone() is not None
        self._seen.add(url)
        return DiscardResult(category, counted=inserted, duplicate=not inserted)

    async def record_step_failure(
        self, url: str, step: FailureStep, reason: str, *, topic: Optional[str] = None
    ) -> DiscardResult:
        """按失败步骤映射到丢弃类别后计入（需求 19.2）。"""
        return await self.record(url, category_for_step(step), reason, topic=topic)

    async def record_fetch_error(self, url: str, error: FetchError) -> DiscardResult:
        """抓取失败。每日更新一律计入 "抓取失败"（含 robots 禁止，需求 14.10）；
        首次构建的 robots 禁止记为 "robots 禁止"：不写 ``discard_records``、不计入 12 类（需求 12.5）。
        """
        category = error.discard_category(self._mode)
        if category == ROBOTS_DENIED_LABEL:
            if url in self._seen:
                return DiscardResult(category, counted=False, duplicate=True)
            self._seen.add(url)
            self._robots_denied.append(url)
            return DiscardResult(category, counted=False)
        return await self.record(url, category, error.reason, topic=None)

    async def record_all(
        self, items: Sequence[tuple[str, str, str]]
    ) -> list[DiscardResult]:
        """顺序记录 ``(url, category, reason)`` 序列，便于批量（如候选在白名单阶段被丢弃）。"""
        return [await self.record(u, c, r) for u, c, r in items]

    # ------------------------------------------------------------------ 查询

    async def counts(self) -> dict[str, int]:
        """本次运行的 12 类计数。"""
        return await fetch_category_counts(self._conn, run_ids=[self._run_id])


# --------------------------------------------------------------------------- 查询函数


async def fetch_category_counts(
    conn: psycopg.AsyncConnection,
    *,
    run_ids: Optional[Sequence[str]] = None,
    run_date: Optional[date] = None,
) -> dict[str, int]:
    """按 12 类零填充的丢弃计数；``run_ids`` / ``run_date`` 同时给出时取交集，都不给则统计全部。

    日报按"当日全部运行"聚合时传入 ``run_date``。
    """
    clauses: list[str] = []
    params: list[object] = []
    if run_ids is not None:
        clauses.append("run_id = ANY(%s::uuid[])")
        params.append(list(run_ids))
    if run_date is not None:
        clauses.append("run_date = %s")
        params.append(run_date)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    cur = await conn.execute(
        f"SELECT category, count(*) FROM discard_records{where} GROUP BY category",  # type: ignore[arg-type]
        params,
    )
    counts = dict.fromkeys(DISCARD_CATEGORIES, 0)
    for category, n in await cur.fetchall():
        counts[category] = int(n)
    return counts


async def list_discards(conn: psycopg.AsyncConnection, run_id: str) -> list[DiscardRecord]:
    """某次运行的丢弃记录，按写入顺序。"""
    cur = await conn.execute(
        "SELECT run_id::text, run_date, url, category, reason, topic FROM discard_records"
        " WHERE run_id = %s::uuid ORDER BY id",
        (run_id,),
    )
    return [DiscardRecord(*row) for row in await cur.fetchall()]


async def count_robots_denied(conn: psycopg.AsyncConnection, run_id: str) -> int:
    """首次构建中被 robots 禁止的 URL 数：``crawl_queue`` 中 ``discarded`` 且 ``error`` 以 "robots 禁止" 开头的行。

    该数量单独展示，不属于 12 类丢弃统计。
    """
    cur = await conn.execute(
        "SELECT count(*) FROM crawl_queue WHERE run_id = %s::uuid AND status = 'discarded'"
        " AND starts_with(error, %s)",
        (run_id, ROBOTS_DENIED_LABEL),
    )
    return int((await cur.fetchone())[0])  # type: ignore[index]
