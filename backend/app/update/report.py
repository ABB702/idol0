"""日报聚合、Markdown 渲染与 ``daily_reports`` 仓储（需求 16.1–16.4、16.7、16.8、16.10、12.9）。

分层：

- 纯数据与纯函数：:class:`Report` 及其子结构（可与 JSON 互转）、:func:`apply_summaries`（填充摘要 / 要点并校验出处编号）、
  :func:`render_report_markdown`（导出内容，同一份报告多次渲染结果相同）；
- 聚合（读数据库）：:func:`build_report`（每日更新）、:func:`build_initial_report`（首次构建，``kind=initial``）；
  聚合**不调用 LLM**：摘要 / 要点由调用方（任务 12.18）传入，未传入且当日有入库时摘要标记"生成失败"，可稍后重新生成；
- 仓储：:func:`save_report`（每个自然日一份，重复保存按日期 upsert 替换并重新触发新日报提醒）、:func:`get_report`、
  :func:`list_reports`、:func:`mark_viewed`、:func:`count_unviewed`、:func:`update_report_content`（重新生成总结，不改变提醒状态）。

口径约定：

- 每日日报聚合"当日全部入库"：``documents.ingest_batch = 当日``（含同日先前运行已入库的部分），主题按
  ai、音视频、java后端、前端 排序，主题内按入库时间（``documents.created_at``，同刻按 ``crawled_at``、来源 URL）升序，
  出处编号 ``n`` 在整份报告内从 1 连续递增；配额已用数 = 该主题当日实际入库的 Document 数与 Child_Chunk 数；
- 丢弃统计取"当日全部**每日更新**运行"的 ``discard_records``（不含同日的首次构建），12 类零填充；
- 首次构建报告：按入口站点（``build_sites``）列出入库 Document 数、Child_Chunk 数、失败数与失败 URL
  （``crawl_queue`` 中 ``failed`` 的行），主题配额 ``quota`` 为 ``None``（渲染为"不适用"）；
  "robots 禁止"**不是 12 类丢弃**，通过 :func:`app.update.discard.count_robots_denied` 单独统计到 ``robots_denied``。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import Any, Final, Optional

import psycopg
from psycopg.types.json import Jsonb

from app.db import update_repo
from app.db.kb_repo import INITIAL_BATCH
from app.update.discard import DISCARD_CATEGORIES, count_robots_denied, fetch_category_counts
from app.update.quota import QUOTAS, TOPICS

__all__ = [
    "FAILED_TEXT",
    "KEY_POINTS_MAX",
    "KIND_DAILY",
    "KIND_INITIAL",
    "NOT_APPLICABLE",
    "NO_NEW_KNOWLEDGE",
    "NO_NEW_TOPIC",
    "REPORT_STATUSES",
    "FailedUrl",
    "KeyPoint",
    "Quota",
    "Report",
    "ReportDoc",
    "ReportListItem",
    "SiteSection",
    "StoredReport",
    "TopicSection",
    "UNKNOWN",
    "apply_summaries",
    "build_initial_report",
    "build_report",
    "count_unviewed",
    "format_time",
    "get_report",
    "list_reports",
    "mark_viewed",
    "render_report_markdown",
    "save_report",
    "update_report_content",
    "validate_key_points",
]

KIND_DAILY: Final = "daily"
KIND_INITIAL: Final = "initial"
REPORT_STATUSES: Final = ("success", "partial")
_STATUS_TEXT: Final = {"success": "成功", "partial": "部分成功"}
_SUMMARY_STATUSES: Final = ("ok", "failed")

UNKNOWN: Final = "未知"
NO_NEW_TOPIC: Final = "今日无新增"
NO_NEW_KNOWLEDGE: Final = "今日无新增知识"
FAILED_TEXT: Final = "生成失败"
NOT_APPLICABLE: Final = "不适用"
KEY_POINTS_MAX: Final = 10


# --------------------------------------------------------------------------- 数据结构


@dataclass(frozen=True, slots=True)
class Quota:
    """某主题的配额使用：已用 / 配额。"""

    pages_used: int
    pages_quota: int
    chunks_used: int
    chunks_quota: int


@dataclass(frozen=True, slots=True)
class ReportDoc:
    """日报中的一篇入库 Document。``summary`` 为 ``None`` 表示尚未生成 / 生成失败。"""

    n: int
    doc_id: str
    title: str
    site: str
    url: str
    author: str
    published_at: str
    summary: Optional[str] = None
    chunks: int = 0


@dataclass(frozen=True, slots=True)
class TopicSection:
    """一个主题的分组。每日日报 ``docs`` 为当日入库的全部 Document；首次构建报告 ``docs`` 为空、``quota`` 为 ``None``。"""

    topic: str
    docs: tuple[ReportDoc, ...] = ()
    doc_count: int = 0
    chunk_count: int = 0
    quota: Optional[Quota] = None


@dataclass(frozen=True, slots=True)
class KeyPoint:
    text: str
    refs: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class FailedUrl:
    url: str
    reason: str


@dataclass(frozen=True, slots=True)
class SiteSection:
    """首次构建报告中的一个入口站点。"""

    site_key: str
    entry_url: str
    status: str
    docs: int
    child_chunks: int
    failed_count: int
    failed_urls: tuple[FailedUrl, ...] = ()


@dataclass(frozen=True, slots=True)
class Report:
    """日报 / 首次构建报告（同一结构）。"""

    kind: str
    date: date
    status: str
    started_at: datetime
    ended_at: datetime
    topics: tuple[TopicSection, ...]
    discard_stats: Mapping[str, int]
    key_points: tuple[KeyPoint, ...] = ()
    summary_status: str = "ok"
    summary_text: Optional[str] = None
    total_docs: int = 0
    run_id: Optional[str] = None
    sites: tuple[SiteSection, ...] = ()
    robots_denied: Optional[int] = None

    @property
    def docs(self) -> list[ReportDoc]:
        """按出处编号升序的全部 Document。"""
        return [d for t in self.topics for d in t.docs]

    # ------------------------------------------------------------------ JSON

    def to_dict(self) -> dict[str, Any]:
        """可 JSON 序列化的内容（写入 ``daily_reports.content``）。"""
        return {
            "kind": self.kind,
            "date": self.date.isoformat(),
            "status": self.status,
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat(),
            "run_id": self.run_id,
            "total_docs": self.total_docs,
            "topics": [
                {
                    "topic": t.topic,
                    "doc_count": t.doc_count,
                    "chunk_count": t.chunk_count,
                    "quota": (
                        None
                        if t.quota is None
                        else {
                            "pages": [t.quota.pages_used, t.quota.pages_quota],
                            "chunks": [t.quota.chunks_used, t.quota.chunks_quota],
                        }
                    ),
                    "docs": [
                        {
                            "n": d.n,
                            "doc_id": d.doc_id,
                            "title": d.title,
                            "site": d.site,
                            "url": d.url,
                            "author": d.author,
                            "published_at": d.published_at,
                            "summary": d.summary,
                            "chunks": d.chunks,
                        }
                        for d in t.docs
                    ],
                }
                for t in self.topics
            ],
            "sites": [
                {
                    "site_key": s.site_key,
                    "entry_url": s.entry_url,
                    "status": s.status,
                    "docs": s.docs,
                    "child_chunks": s.child_chunks,
                    "failed_count": s.failed_count,
                    "failed_urls": [{"url": f.url, "reason": f.reason} for f in s.failed_urls],
                }
                for s in self.sites
            ],
            "robots_denied": self.robots_denied,
            "discard_stats": dict(self.discard_stats),
            "key_points": [{"text": k.text, "refs": list(k.refs)} for k in self.key_points],
            "summary_text": self.summary_text,
            "summary_status": self.summary_status,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Report":
        topics = tuple(
            TopicSection(
                topic=t["topic"],
                docs=tuple(
                    ReportDoc(
                        n=d["n"],
                        doc_id=d["doc_id"],
                        title=d["title"],
                        site=d["site"],
                        url=d["url"],
                        author=d["author"],
                        published_at=d["published_at"],
                        summary=d.get("summary"),
                        chunks=d.get("chunks", 0),
                    )
                    for d in t.get("docs", [])
                ),
                doc_count=t.get("doc_count", 0),
                chunk_count=t.get("chunk_count", 0),
                quota=(
                    None
                    if t.get("quota") is None
                    else Quota(*t["quota"]["pages"], *t["quota"]["chunks"])
                ),
            )
            for t in data.get("topics", [])
        )
        sites = tuple(
            SiteSection(
                site_key=s["site_key"],
                entry_url=s["entry_url"],
                status=s["status"],
                docs=s["docs"],
                child_chunks=s["child_chunks"],
                failed_count=s["failed_count"],
                failed_urls=tuple(FailedUrl(f["url"], f["reason"]) for f in s.get("failed_urls", [])),
            )
            for s in data.get("sites", [])
        )
        stats = dict.fromkeys(DISCARD_CATEGORIES, 0)
        stats.update({k: int(v) for k, v in (data.get("discard_stats") or {}).items()})
        return cls(
            kind=data["kind"],
            date=date.fromisoformat(data["date"]),
            status=data["status"],
            started_at=datetime.fromisoformat(data["started_at"]),
            ended_at=datetime.fromisoformat(data["ended_at"]),
            topics=topics,
            discard_stats=stats,
            key_points=tuple(KeyPoint(k["text"], tuple(k["refs"])) for k in data.get("key_points", [])),
            summary_status=data.get("summary_status", "ok"),
            summary_text=data.get("summary_text"),
            total_docs=data.get("total_docs", 0),
            run_id=data.get("run_id"),
            sites=sites,
            robots_denied=data.get("robots_denied"),
        )


# --------------------------------------------------------------------------- 纯函数


def format_time(value: datetime) -> str:
    """本地时区的 ``YYYY-MM-DD HH:MM:SS``（无时区信息的时间按本地时间处理）。"""
    return value.astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _blank_to_unknown(value: Optional[str]) -> str:
    text = (value or "").strip()
    return text or UNKNOWN


def validate_key_points(key_points: Sequence[KeyPoint], total_docs: int) -> None:
    """要点校验：当日入库为 0 时不得有要点；否则 1–10 条，每条至少 1 个出处编号且都在 ``1..total_docs`` 内。"""
    if total_docs == 0:
        if key_points:
            raise ValueError("当日入库为 0 时不应有知识要点")
        return
    if not key_points:
        return  # 允许为空：表示尚未生成（配合 summary_status="failed"）
    if len(key_points) > KEY_POINTS_MAX:
        raise ValueError(f"知识要点不能超过 {KEY_POINTS_MAX} 条")
    for point in key_points:
        if not point.refs:
            raise ValueError("每条知识要点至少要有 1 个出处编号")
        for ref in point.refs:
            if not 1 <= ref <= total_docs:
                raise ValueError(f"出处编号 {ref} 超出范围 1..{total_docs}")


def apply_summaries(
    report: Report,
    *,
    summaries: Optional[Mapping[str, str]] = None,
    key_points: Optional[Sequence[KeyPoint]] = None,
    summary_status: Optional[str] = None,
) -> Report:
    """把摘要（按 ``doc_id``）与要点填入报告，返回新报告；不改动其余内容。

    - 当日入库为 0：总结固定为"今日无新增知识"、无要点、状态 ``ok``；
    - 否则 ``summary_status`` 缺省时：每篇都有摘要且有要点则 ``ok``，否则 ``failed``（界面显示"生成失败"）；
    - 要点的出处编号必须落在 ``1..总篇数``，否则 :class:`ValueError`。
    """
    if summary_status is not None and summary_status not in _SUMMARY_STATUSES:
        raise ValueError(f"summary_status 取值非法：{summary_status!r}")
    if report.total_docs == 0:
        return replace(report, key_points=(), summary_status="ok", summary_text=NO_NEW_KNOWLEDGE)

    points = tuple(key_points if key_points is not None else report.key_points)
    validate_key_points(points, report.total_docs)
    summaries = summaries or {}
    topics = tuple(
        replace(
            t,
            docs=tuple(
                replace(d, summary=summaries[d.doc_id]) if d.doc_id in summaries else d for d in t.docs
            ),
        )
        for t in report.topics
    )
    if summary_status is None:
        complete = bool(points) and all(d.summary for t in topics for d in t.docs)
        summary_status = "ok" if complete else "failed"
    return replace(report, topics=topics, key_points=points, summary_status=summary_status, summary_text=None)


def _discard_lines(stats: Mapping[str, int]) -> list[str]:
    lines = ["| 类别 | 数量 |", "| --- | --- |"]
    lines += [f"| {c} | {int(stats.get(c, 0))} |" for c in DISCARD_CATEGORIES]
    return lines


def _quota_text(quota: Optional[Quota]) -> str:
    if quota is None:
        return f"配额：{NOT_APPLICABLE}"
    return (
        f"配额：页面 {quota.pages_used} / {quota.pages_quota}，"
        f"Child_Chunk {quota.chunks_used} / {quota.chunks_quota}"
    )


def render_report_markdown(report: Report) -> str:
    """把报告渲染为 Markdown（需求 16.8）：包含日期、状态、起止时间、主题分组与每篇 Document 的全部字段、
    配额、丢弃统计、知识要点总结；首次构建报告改为按入口站点列出，并单独展示 robots 禁止数量。
    纯函数：同一报告多次渲染结果逐字符相同。
    """
    initial = report.kind == KIND_INITIAL
    out: list[str] = [f"# {'首次构建报告' if initial else '每日日报'} {report.date.isoformat()}", ""]
    out += [
        f"- 结束状态：{_STATUS_TEXT.get(report.status, report.status)}",
        f"- 开始时间：{format_time(report.started_at)}",
        f"- 结束时间：{format_time(report.ended_at)}",
        f"- 入库 Document 总数：{report.total_docs}",
        "",
    ]

    if initial:
        out += ["## 入口站点", ""]
        for s in report.sites:
            out += [
                f"### {s.site_key}",
                "",
                f"- 入口：{s.entry_url}",
                f"- 状态：{s.status}",
                f"- 已入库 Document 数：{s.docs}",
                f"- Child_Chunk 数：{s.child_chunks}",
                f"- 失败数：{s.failed_count}",
            ]
            if s.failed_urls:
                out.append("- 失败 URL：")
                out += [f"  - {f.url}（{f.reason}）" for f in s.failed_urls]
            out.append("")
        out += ["## 主题配额", ""]
        out += [
            f"- {t.topic}：Document {t.doc_count}，Child_Chunk {t.chunk_count}（{_quota_text(t.quota)}）"
            for t in report.topics
        ]
        out.append("")
        if report.robots_denied is not None:
            out += [
                "## robots 禁止",
                "",
                f"被 robots.txt 禁止的 URL：{report.robots_denied}（不属于丢弃类别，未计入下方丢弃统计）",
                "",
            ]
    else:
        out += ["## 知识要点总结", ""]
        if report.summary_text:
            out.append(report.summary_text)
        elif report.summary_status != "ok" or not report.key_points:
            out.append(FAILED_TEXT)
        else:
            out += [f"- {k.text} {''.join(f'[{r}]' for r in k.refs)}" for k in report.key_points]
        out.append("")

        out += ["## 主题", ""]
        for t in report.topics:
            out += [f"### {t.topic}", "", _quota_text(t.quota), ""]
            if not t.docs:
                out += [NO_NEW_TOPIC, ""]
                continue
            for d in t.docs:
                out += [
                    f"#### [{d.n}] {d.title}",
                    "",
                    f"- 来源站点：{d.site}",
                    f"- 原文：{d.url}",
                    f"- 作者：{d.author}",
                    f"- 发布时间：{d.published_at}",
                    f"- 摘要：{d.summary if d.summary else FAILED_TEXT}",
                    "",
                ]

    out += ["## 丢弃统计", "", *_discard_lines(report.discard_stats), ""]
    return "\n".join(out)


# --------------------------------------------------------------------------- 聚合


def _check_finish(status: str) -> None:
    if status not in REPORT_STATUSES:
        raise ValueError(f"日报只在成功或部分成功时生成，状态取值非法：{status!r}")


async def build_report(
    conn: psycopg.AsyncConnection,
    run_id: str,
    *,
    status: str,
    ended_at: datetime,
    summaries: Optional[Mapping[str, str]] = None,
    key_points: Optional[Sequence[KeyPoint]] = None,
    summary_status: Optional[str] = None,
) -> Report:
    """聚合 ``run_id`` 所属自然日（``run_date``）的每日日报（需求 16.1–16.4）。

    ``status`` / ``ended_at`` 由调用方给出（报告在运行记录流转到终态之前生成）。摘要 / 要点见 :func:`apply_summaries`。
    运行不存在或不是每日更新 → :class:`ValueError`。
    """
    _check_finish(status)
    run = await update_repo.get_run(conn, run_id)
    if run is None or run.kind != "daily":
        raise ValueError(f"找不到每日更新记录：{run_id}")
    day = run.run_date

    cur = await conn.execute(
        "SELECT d.id::text, d.topic, d.title, d.source_site, d.source_url, d.author, d.published_at,"
        "       (SELECT count(*) FROM child_chunks c WHERE c.document_id = d.id)"
        "  FROM documents d WHERE d.ingest_batch = %s"
        " ORDER BY d.created_at, d.crawled_at, d.source_url",
        (day.isoformat(),),
    )
    by_topic: dict[str, list[tuple]] = {t: [] for t in TOPICS}
    for row in await cur.fetchall():
        by_topic.setdefault(row[1], []).append(row)

    n = 0
    sections: list[TopicSection] = []
    for topic in TOPICS:
        docs: list[ReportDoc] = []
        for doc_id, _topic, title, site, url, author, published_at, chunks in by_topic.get(topic, []):
            n += 1
            docs.append(
                ReportDoc(
                    n=n,
                    doc_id=doc_id,
                    title=(title or "").strip() or url,
                    site=site,
                    url=url,
                    author=_blank_to_unknown(author),
                    published_at=format_time(published_at) if published_at else UNKNOWN,
                    chunks=int(chunks),
                )
            )
        pages_quota, chunks_quota = QUOTAS[topic]
        chunk_total = sum(d.chunks for d in docs)
        sections.append(
            TopicSection(
                topic=topic,
                docs=tuple(docs),
                doc_count=len(docs),
                chunk_count=chunk_total,
                quota=Quota(len(docs), pages_quota, chunk_total, chunks_quota),
            )
        )

    cur = await conn.execute(
        "SELECT id::text FROM update_runs WHERE kind = 'daily' AND run_date = %s", (day,)
    )
    daily_run_ids = [r[0] for r in await cur.fetchall()]
    stats = await fetch_category_counts(conn, run_ids=daily_run_ids, run_date=day)

    report = Report(
        kind=KIND_DAILY,
        date=day,
        status=status,
        started_at=run.started_at,
        ended_at=ended_at,
        topics=tuple(sections),
        discard_stats=stats,
        total_docs=n,
        run_id=run.id,
    )
    return apply_summaries(report, summaries=summaries, key_points=key_points, summary_status=summary_status)


async def build_initial_report(
    conn: psycopg.AsyncConnection, run_id: str, *, status: str, ended_at: datetime
) -> Report:
    """聚合首次构建报告（需求 12.9）：按入口站点列出入库数、Child_Chunk 数、失败数与失败 URL；配额"不适用"；
    robots 禁止数量单独展示（不混入 12 类丢弃统计）。运行不存在或不是首次构建 → :class:`ValueError`。
    """
    _check_finish(status)
    run = await update_repo.get_run(conn, run_id)
    if run is None or run.kind != "initial":
        raise ValueError(f"找不到首次构建记录：{run_id}")

    cur = await conn.execute(
        "SELECT site_key, entry_url, status, docs_ingested, child_chunks, failed_count"
        "  FROM build_sites WHERE run_id = %s::uuid ORDER BY site_key",
        (run_id,),
    )
    site_rows = await cur.fetchall()
    cur = await conn.execute(
        "SELECT site_key, url, COALESCE(error, '') FROM crawl_queue"
        " WHERE run_id = %s::uuid AND status = 'failed' ORDER BY id",
        (run_id,),
    )
    failed: dict[str, list[FailedUrl]] = {}
    for site_key, url, error in await cur.fetchall():
        failed.setdefault(site_key, []).append(FailedUrl(url, error))
    sites = tuple(
        SiteSection(k, entry, st, int(docs), int(chunks), int(nfail), tuple(failed.get(k, ())))
        for k, entry, st, docs, chunks, nfail in site_rows
    )

    cur = await conn.execute(
        "SELECT d.topic, count(*), COALESCE(sum((SELECT count(*) FROM child_chunks c WHERE c.document_id = d.id)), 0)"
        "  FROM documents d WHERE d.ingest_batch = %s AND d.run_id = %s::uuid GROUP BY d.topic",
        (INITIAL_BATCH, run_id),
    )
    per_topic = {t: (int(n), int(c)) for t, n, c in await cur.fetchall()}
    topics = tuple(
        TopicSection(topic=t, doc_count=per_topic.get(t, (0, 0))[0], chunk_count=per_topic.get(t, (0, 0))[1])
        for t in TOPICS
    )

    return Report(
        kind=KIND_INITIAL,
        date=run.run_date,
        status=status,
        started_at=run.started_at,
        ended_at=ended_at,
        topics=topics,
        discard_stats=await fetch_category_counts(conn, run_ids=[run_id]),
        total_docs=sum(s.docs for s in sites),
        run_id=run.id,
        sites=sites,
        robots_denied=await count_robots_denied(conn, run_id),
    )


# --------------------------------------------------------------------------- 仓储


@dataclass(frozen=True, slots=True)
class StoredReport:
    """``daily_reports`` 的一行（含解析后的报告）。``viewed_at`` 为空表示仍需"新日报"提醒。"""

    id: str
    report: Report
    viewed_at: Optional[datetime]
    created_at: datetime


@dataclass(frozen=True, slots=True)
class ReportListItem:
    """日报列表项：日期、结束状态、入库总数（需求 16.6）。"""

    id: str
    kind: str
    report_date: date
    status: str
    summary_status: str
    total_docs: int
    ended_at: datetime
    viewed_at: Optional[datetime]


_COLS: Final = "id::text, content, viewed_at, created_at"


def _stored(row: tuple) -> StoredReport:
    id_, content, viewed_at, created_at = row
    if isinstance(content, str):
        content = json.loads(content)
    return StoredReport(id_, Report.from_dict(content), viewed_at, created_at)


def _clean_json(value: Any) -> Any:
    # jsonb 无法存储 NUL
    if isinstance(value, str):
        return value.replace("\x00", "\ufffd")
    if isinstance(value, Mapping):
        return {_clean_json(str(k)): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    return value


def _check_kind(kind: str) -> None:
    if kind not in (KIND_DAILY, KIND_INITIAL):
        raise ValueError(f"kind 取值非法：{kind!r}")


async def save_report(conn: psycopg.AsyncConnection, report: Report) -> StoredReport:
    """持久化报告。

    - 每日日报：按 ``report_date`` upsert，同一自然日只保留最新一份（需求 16.10）；替换后 ``viewed_at`` 复位为空，
      重新触发新日报提醒（需求 16.7）；
    - 首次构建报告：同一 ``run_id`` 只保留一份（重复保存则替换）。
    """
    _check_kind(report.kind)
    _check_finish(report.status)
    if report.summary_status not in _SUMMARY_STATUSES:
        raise ValueError(f"summary_status 取值非法：{report.summary_status!r}")
    content = Jsonb(_clean_json(report.to_dict()))
    params = (
        report.kind, report.date, report.run_id, report.status, report.started_at, report.ended_at,
        content, report.summary_status,
    )
    async with conn.transaction():
        if report.kind == KIND_DAILY:
            cur = await conn.execute(
                "INSERT INTO daily_reports (kind, report_date, run_id, status, started_at, ended_at, content,"
                " summary_status) VALUES (%s, %s, %s::uuid, %s, %s, %s, %s, %s)"
                " ON CONFLICT (report_date) WHERE kind = 'daily' DO UPDATE SET"
                " run_id = EXCLUDED.run_id, status = EXCLUDED.status, started_at = EXCLUDED.started_at,"
                " ended_at = EXCLUDED.ended_at, content = EXCLUDED.content,"
                " summary_status = EXCLUDED.summary_status, viewed_at = NULL, created_at = now()"
                f" RETURNING {_COLS}",  # type: ignore[arg-type]
                params,
            )
        else:
            if report.run_id is not None:
                await conn.execute(
                    "DELETE FROM daily_reports WHERE kind = 'initial' AND run_id = %s::uuid", (report.run_id,)
                )
            cur = await conn.execute(
                "INSERT INTO daily_reports (kind, report_date, run_id, status, started_at, ended_at, content,"
                " summary_status) VALUES (%s, %s, %s::uuid, %s, %s, %s, %s, %s)"
                f" RETURNING {_COLS}",  # type: ignore[arg-type]
                params,
            )
        row = await cur.fetchone()
    assert row is not None
    return _stored(row)


async def get_report(
    conn: psycopg.AsyncConnection, report_date: date, kind: str = KIND_DAILY
) -> Optional[StoredReport]:
    """某自然日的报告；首次构建报告同日有多份时取最新的一份。"""
    _check_kind(kind)
    cur = await conn.execute(
        f"SELECT {_COLS} FROM daily_reports WHERE kind = %s AND report_date = %s"  # type: ignore[arg-type]
        " ORDER BY created_at DESC, id LIMIT 1",
        (kind, report_date),
    )
    row = await cur.fetchone()
    return _stored(row) if row else None


async def list_reports(
    conn: psycopg.AsyncConnection, *, kind: Optional[str] = None
) -> list[ReportListItem]:
    """按日期倒序列出报告（同日按生成时间倒序）；``kind`` 非空时只列该类型。"""
    if kind is not None:
        _check_kind(kind)
    cur = await conn.execute(
        "SELECT id::text, kind, report_date, status, summary_status,"
        "       COALESCE((content->>'total_docs')::int, 0), ended_at, viewed_at"
        "  FROM daily_reports WHERE (%s::text IS NULL OR kind = %s)"
        " ORDER BY report_date DESC, created_at DESC, id",
        (kind, kind),
    )
    return [ReportListItem(*row) for row in await cur.fetchall()]


async def mark_viewed(
    conn: psycopg.AsyncConnection, report_date: date, kind: str = KIND_DAILY
) -> bool:
    """用户打开详情后清除新日报提醒（保留首次打开时间）；报告不存在返回 ``False``。"""
    _check_kind(kind)
    cur = await conn.execute(
        "UPDATE daily_reports SET viewed_at = COALESCE(viewed_at, now())"
        " WHERE kind = %s AND report_date = %s RETURNING id",
        (kind, report_date),
    )
    return await cur.fetchone() is not None


async def count_unviewed(conn: psycopg.AsyncConnection, *, kind: Optional[str] = None) -> int:
    """尚未打开详情的报告数（大于 0 时日报入口显示提醒）。"""
    if kind is not None:
        _check_kind(kind)
    cur = await conn.execute(
        "SELECT count(*) FROM daily_reports WHERE viewed_at IS NULL AND (%s::text IS NULL OR kind = %s)",
        (kind, kind),
    )
    return int((await cur.fetchone())[0])  # type: ignore[index]


async def update_report_content(conn: psycopg.AsyncConnection, report: Report) -> Optional[StoredReport]:
    """替换已保存每日日报的内容（用于"重新生成总结"）；不改变 ``viewed_at``。报告不存在返回 ``None``。"""
    if report.kind != KIND_DAILY:
        raise ValueError("只支持更新每日日报")
    cur = await conn.execute(
        "UPDATE daily_reports SET content = %s, summary_status = %s"
        f" WHERE kind = 'daily' AND report_date = %s RETURNING {_COLS}",  # type: ignore[arg-type]
        (Jsonb(_clean_json(report.to_dict())), report.summary_status, report.date),
    )
    row = await cur.fetchone()
    return _stored(row) if row else None
