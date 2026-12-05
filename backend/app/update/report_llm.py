"""日报摘要与知识要点生成（任务 12.18；需求 16.5、16.9）。

输入为当日全部入库 Document 的出处编号、标题与正文前约 800 字；一次 LLM 调用要求返回 JSON：
``{"summaries": [{"n", "summary"}], "key_points": [{"text", "refs"}]}``。

代码负责校验（不信任模型输出）：

- 摘要：覆盖 ``1..总篇数`` 中的每个编号恰好一条，每条去首尾空白后 1–100 字符；
- 要点：1–10 条，每条文本非空，``refs`` 非空且全部为 ``1..总篇数`` 内的整数（去重后升序）。

校验失败重试一次（总共最多 2 次请求）；仍失败、调用失败或整体超过 60 秒，则返回 ``summary_status="failed"`` 的报告
（界面显示"生成失败"），报告其余内容保持不变，之后可用 :func:`regenerate_summary` 重新生成。
当日入库为 0 时不调用 LLM，总结为"今日无新增知识"。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Final, Protocol

import psycopg

from app.agents.prompts import get_report_summary_prompt
from app.update.report import KEY_POINTS_MAX, KeyPoint, Report, apply_summaries

logger = logging.getLogger(__name__)

__all__ = [
    "EXCERPT_CHARS",
    "REPORT_LLM_TIMEOUT",
    "SUMMARY_MAX",
    "ReportLLM",
    "ReportOutputError",
    "fetch_document_excerpts",
    "generate_report_summary",
    "parse_report_output",
    "regenerate_summary",
]

EXCERPT_CHARS: Final = 800
REPORT_LLM_TIMEOUT: Final = 60.0  # 整个生成（含一次重试）的总时限
SUMMARY_MIN: Final = 1
SUMMARY_MAX: Final = 100
MAX_ATTEMPTS: Final = 2
REPORT_MAX_TOKENS: Final = 4000

ExcerptFetcher = Callable[[Sequence[str]], Awaitable[Mapping[str, str]]]


class ReportLLM(Protocol):
    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        timeout: float,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        call_type: str = "complete",
        retry: bool = True,
    ) -> str: ...


class ReportOutputError(ValueError):
    """模型输出未通过校验。"""


async def fetch_document_excerpts(
    conn: psycopg.AsyncConnection[Any], doc_ids: Sequence[str]
) -> dict[str, str]:
    """取 Document 正文前 ``EXCERPT_CHARS`` 个字符，返回 ``{doc_id: 节选}``。"""
    if not doc_ids:
        return {}
    cur = await conn.execute(
        "SELECT id::text, left(markdown, %s) FROM documents WHERE id = ANY(%s::uuid[])",
        (EXCERPT_CHARS, list(doc_ids)),
    )
    return {row[0]: row[1] for row in await cur.fetchall()}


def build_messages(report: Report, excerpts: Mapping[str, str]) -> list[dict[str, str]]:
    """系统提示词 + 一条含全部文章编号、标题与正文节选的 user 消息。"""
    parts = [f"当日共 {report.total_docs} 篇文章，出处编号 1 至 {report.total_docs}。"]
    for doc in report.docs:
        parts.append(f"【文章 {doc.n}】标题：{doc.title}\n正文节选：\n{excerpts.get(doc.doc_id, '')[:EXCERPT_CHARS]}")
    return [
        {"role": "system", "content": get_report_summary_prompt()},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


_FENCE_RE = re.compile(r"\A```[^\n`]*\n(.*?)\n?[ \t]*```\Z", re.DOTALL)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_report_output(
    raw: str, doc_ids_by_n: Mapping[int, str]
) -> tuple[dict[str, str], tuple[KeyPoint, ...]]:
    """解析并校验模型输出，返回 ``({doc_id: 摘要}, 要点)``；不合法抛 :class:`ReportOutputError`。"""
    text = (raw or "").strip()
    m = _FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ReportOutputError(f"不是合法的 JSON：{exc}") from exc
    if not isinstance(data, dict):
        raise ReportOutputError("输出不是 JSON 对象")

    total = len(doc_ids_by_n)
    raw_summaries = data.get("summaries")
    if not isinstance(raw_summaries, list):
        raise ReportOutputError("缺少 summaries 列表")
    summaries: dict[str, str] = {}
    for item in raw_summaries:
        if not isinstance(item, dict) or not _is_int(item.get("n")) or not isinstance(item.get("summary"), str):
            raise ReportOutputError("summaries 中存在格式错误的条目")
        n, summary = item["n"], item["summary"].strip()
        if n not in doc_ids_by_n:
            raise ReportOutputError(f"摘要编号 {n} 超出范围 1..{total}")
        if doc_ids_by_n[n] in summaries:
            raise ReportOutputError(f"摘要编号 {n} 重复")
        if not SUMMARY_MIN <= len(summary) <= SUMMARY_MAX:
            raise ReportOutputError(f"编号 {n} 的摘要长度 {len(summary)} 不在 {SUMMARY_MIN}–{SUMMARY_MAX} 内")
        summaries[doc_ids_by_n[n]] = summary
    if len(summaries) != total:
        raise ReportOutputError(f"摘要数量 {len(summaries)} 与文章数量 {total} 不一致")

    raw_points = data.get("key_points")
    if not isinstance(raw_points, list) or not 1 <= len(raw_points) <= KEY_POINTS_MAX:
        raise ReportOutputError(f"key_points 必须是 1–{KEY_POINTS_MAX} 条的列表")
    points: list[KeyPoint] = []
    for item in raw_points:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
            raise ReportOutputError("key_points 中存在文本为空或格式错误的条目")
        refs = item.get("refs")
        if not isinstance(refs, list) or not refs or not all(_is_int(r) for r in refs):
            raise ReportOutputError("每条要点至少需要 1 个整数出处编号")
        if any(r not in doc_ids_by_n for r in refs):
            raise ReportOutputError(f"要点出处编号超出范围 1..{total}")
        points.append(KeyPoint(item["text"].strip(), tuple(sorted(set(refs)))))
    return summaries, tuple(points)


async def _generate(
    llm: ReportLLM, report: Report, excerpts: Mapping[str, str]
) -> tuple[dict[str, str], tuple[KeyPoint, ...]]:
    doc_ids_by_n = {d.n: d.doc_id for d in report.docs}
    messages = build_messages(report, excerpts)
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw = await llm.complete(
            messages,
            timeout=REPORT_LLM_TIMEOUT,
            json_mode=True,
            temperature=0.3,
            max_tokens=REPORT_MAX_TOKENS,
            call_type="report_summary",
        )
        try:
            return parse_report_output(raw, doc_ids_by_n)
        except ReportOutputError as exc:
            last_error = exc
            logger.warning("日报摘要输出校验失败（第 %d 次）：%s", attempt, exc)
    assert last_error is not None
    raise last_error


async def generate_report_summary(
    llm: ReportLLM,
    report: Report,
    fetch_excerpts: ExcerptFetcher,
    *,
    timeout: float = REPORT_LLM_TIMEOUT,
) -> Report:
    """为报告生成摘要与要点。不抛出业务异常；失败时返回 ``summary_status="failed"`` 的报告。"""
    if report.total_docs == 0:
        return apply_summaries(report)  # 今日无新增知识，不调用 LLM
    try:
        excerpts = await fetch_excerpts([d.doc_id for d in report.docs])
        summaries, points = await asyncio.wait_for(_generate(llm, report, excerpts), timeout)
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        logger.error("日报摘要生成超过 %g 秒，标记为生成失败", timeout)
        return apply_summaries(report, summary_status="failed")
    except Exception as exc:  # noqa: BLE001 - LLM 调用失败 / 校验失败 / 读取节选失败
        logger.error("日报摘要生成失败：%s: %s", type(exc).__name__, exc)
        return apply_summaries(report, summary_status="failed")
    return apply_summaries(report, summaries=summaries, key_points=points, summary_status="ok")


async def regenerate_summary(
    llm: ReportLLM, conn: psycopg.AsyncConnection[Any], report: Report
) -> Report:
    """"重新生成总结"：基于已有报告重新生成（节选从数据库读取）。"""

    async def fetch(ids: Sequence[str]) -> Mapping[str, str]:
        return await fetch_document_excerpts(conn, ids)

    return await generate_report_summary(llm, report, fetch)
