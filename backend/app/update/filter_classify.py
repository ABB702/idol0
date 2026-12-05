"""内容过滤与主题分类（需求 15.1–15.3、15.6–15.8、14.3、14.4；设计第 7 节）。

一次 LLM 调用同时给出过滤特征与主题标签；模型只标注特征（``article_type``、三个丢弃类别标志、
``official_account_hint``、``topic``、``reason``），**保留 / 丢弃与丢弃类别由本模块代码判定**：

- 丢弃类别优先级："营销广告" > "引流课程" > "面试刷题水文"，同时命中取最高者；
- 社区站（juejin.cn、cloud.tencent.com/developer）：未命中丢弃类别时，须同时满足 (a) 文章类型为
  实践经验 / 踩坑记录 / 教程，(b) 发布账号不是官方团队账号，否则丢弃为"不符合收录类型"；
  官方账号 = 适配器的官方认证标识 **或** 模型的 ``official_account_hint``（适配器无法识别时由提示兜底）；
- 技术团队站（tech.meituan.com、web.toutiao.com）：只看丢弃类别，不检查文章类型与账号；
- 过滤判定先于主题：丢弃类别（含"不符合收录类型"）优先于"非主题"；通过过滤后主题为"非主题"才丢弃为"非主题"；
- 理由截断到 100 字符；丢弃类别仅在丢弃时出现；
- 调用 30 秒超时，按 ``LLMClient.complete`` 内置的 ``call_with_retry`` 退避重试；仍失败或输出无法解析，
  结果为丢弃类别"过滤失败"。

丢弃类别字符串均落在数据库 ``discard_records.category`` CHECK 的 12 类之内。
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Protocol

from app.agents.prompts import get_content_filter_prompt
from app.llm.errors import LLMError

logger = logging.getLogger("update.filter_classify")

FILTER_TIMEOUT: Final[float] = 30.0  # 单次调用超时（需求 15.8）
REASON_MAX_LEN: Final[int] = 100  # 判定理由长度上限（需求 15.3）
BODY_EXCERPT_CHARS: Final[int] = 1500  # 发送给模型的正文节选长度
FIELD_MAX_CHARS: Final[int] = 500  # 标题、作者等短字段的长度上限
FILTER_MAX_TOKENS: Final[int] = 400

# 丢弃原因类别（均在数据库 12 类 CHECK 之内）
CATEGORY_MARKETING: Final[str] = "营销广告"
CATEGORY_LEAD_GEN: Final[str] = "引流课程"
CATEGORY_INTERVIEW_DRILL: Final[str] = "面试刷题水文"
CATEGORY_UNFIT_TYPE: Final[str] = "不符合收录类型"
CATEGORY_NON_TOPIC: Final[str] = "非主题"
CATEGORY_FILTER_FAILED: Final[str] = "过滤失败"

TOPIC_NONE: Final[str] = "非主题"
TOPICS: Final[tuple[str, ...]] = ("ai", "音视频", "java后端", "前端")


class SourceKind(StrEnum):
    """来源站点类别：决定是否检查文章类型与发布账号。"""

    COMMUNITY = "community"  # 社区站：juejin.cn、cloud.tencent.com/developer
    TECH_TEAM = "tech_team"  # 技术团队站：tech.meituan.com、web.toutiao.com 指定账号页


class ArticleType(StrEnum):
    PRACTICE = "practice"
    PITFALL = "pitfall"
    TUTORIAL = "tutorial"
    OTHER = "other"


KEEP_ARTICLE_TYPES: Final[frozenset[ArticleType]] = frozenset(
    {ArticleType.PRACTICE, ArticleType.PITFALL, ArticleType.TUTORIAL}
)


@dataclass(frozen=True, slots=True)
class FilterSignals:
    """模型标注的特征信号。"""

    article_type: ArticleType
    is_marketing: bool
    is_lead_gen: bool
    is_interview_drill: bool
    official_account_hint: bool
    topic: str  # TOPICS 之一或 "非主题"
    reason: str = ""


@dataclass(frozen=True, slots=True)
class FilterDecision:
    """过滤判定（不含主题）：``keep`` 为 False 时 ``discard_category`` 必有值，保留时恒为 None。"""

    keep: bool
    discard_category: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class FilterClassifyResult:
    """过滤 + 分类的最终结果。

    - 保留：``keep=True``，``topic`` 为四个主题之一，``discard_category`` 为 None；
    - 丢弃：``keep=False``，``discard_category`` 为 12 类之一；``topic`` 为模型给出的主题
      （过滤失败时为 None，仅供参考）；
    - ``reason`` 不超过 100 字符。
    """

    keep: bool
    topic: str | None
    discard_category: str | None
    reason: str
    signals: FilterSignals | None = None

    @property
    def failed(self) -> bool:
        return self.discard_category == CATEGORY_FILTER_FAILED


class FilterParseError(ValueError):
    """模型输出无法解析或字段取值非法。"""


class FilterLLM(Protocol):
    """过滤分类所需的 LLM 能力；``app.llm.client.LLMClient`` 满足该协议。"""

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


# --------------------------------------------------------------------------- 纯判定逻辑


def truncate_reason(reason: object, limit: int = REASON_MAX_LEN) -> str:
    """理由去除首尾空白并截断到 ``limit`` 个字符；非字符串视为空。"""
    if not isinstance(reason, str):
        return ""
    return reason.strip()[:limit]


def discard_category_of(signals: FilterSignals) -> str | None:
    """丢弃类别判定，优先级 营销广告 > 引流课程 > 面试刷题水文；均未命中返回 None。"""
    if signals.is_marketing:
        return CATEGORY_MARKETING
    if signals.is_lead_gen:
        return CATEGORY_LEAD_GEN
    if signals.is_interview_drill:
        return CATEGORY_INTERVIEW_DRILL
    return None


def is_official_account(signals: FilterSignals, adapter_official: bool | None = None) -> bool:
    """发布账号是否为官方团队账号：适配器认证标识为主，模型提示为辅（任一为真即官方）。"""
    return bool(adapter_official) or signals.official_account_hint


def decide_filter(
    source_kind: SourceKind | str,
    signals: FilterSignals,
    adapter_official: bool | None = None,
) -> FilterDecision:
    """依据来源类别与模型信号判定保留 / 丢弃（需求 15.1、15.2、15.3、15.6、15.7），不考虑主题。"""
    kind = SourceKind(source_kind)
    reason = truncate_reason(signals.reason)

    category = discard_category_of(signals)
    if category is not None:
        return FilterDecision(False, category, reason or category)

    if kind is SourceKind.COMMUNITY and (
        signals.article_type not in KEEP_ARTICLE_TYPES or is_official_account(signals, adapter_official)
    ):
        return FilterDecision(False, CATEGORY_UNFIT_TYPE, reason or CATEGORY_UNFIT_TYPE)

    return FilterDecision(True, None, reason or "保留")


def combine(
    source_kind: SourceKind | str,
    signals: FilterSignals,
    adapter_official: bool | None = None,
) -> FilterClassifyResult:
    """过滤判定与主题合并：丢弃类别优先于"非主题"；通过过滤后主题为"非主题"则丢弃（需求 14.4）。"""
    decision = decide_filter(source_kind, signals, adapter_official)
    topic = signals.topic if signals.topic in TOPICS or signals.topic == TOPIC_NONE else None
    if not decision.keep:
        return FilterClassifyResult(False, topic, decision.discard_category, decision.reason, signals)
    if signals.topic not in TOPICS:
        reason = truncate_reason(signals.reason) or CATEGORY_NON_TOPIC
        return FilterClassifyResult(False, TOPIC_NONE, CATEGORY_NON_TOPIC, reason, signals)
    return FilterClassifyResult(True, signals.topic, None, decision.reason, signals)


def failure_result(message: str) -> FilterClassifyResult:
    """调用失败 / 输出无法解析时的结果：丢弃，类别"过滤失败"。"""
    return FilterClassifyResult(False, None, CATEGORY_FILTER_FAILED, truncate_reason(message) or CATEGORY_FILTER_FAILED)


# --------------------------------------------------------------------------- 输出解析

_FENCE_RE = re.compile(r"\A```[^\n`]*\n(.*?)\n?[ \t]*```\Z", re.DOTALL)


def parse_signals(raw: object) -> FilterSignals:
    """解析并校验模型输出；缺字段、类型错误或枚举取值非法时抛出 :class:`FilterParseError`。"""
    if not isinstance(raw, str):
        raise FilterParseError("模型输出不是文本")
    text = raw.strip()
    m = _FENCE_RE.match(text)
    if m is not None:
        text = m.group(1).strip()
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise FilterParseError(f"输出不是合法 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise FilterParseError("输出不是 JSON 对象")

    def flag(name: str) -> bool:
        value = data.get(name)
        if not isinstance(value, bool):
            raise FilterParseError(f"字段 {name} 缺失或不是布尔值")
        return value

    article_type_raw = data.get("article_type")
    try:
        article_type = ArticleType(article_type_raw)
    except ValueError:
        raise FilterParseError(f"article_type 取值非法: {article_type_raw!r}") from None
    topic = data.get("topic")
    if not isinstance(topic, str) or (topic not in TOPICS and topic != TOPIC_NONE):
        raise FilterParseError(f"topic 取值非法: {topic!r}")

    return FilterSignals(
        article_type=article_type,
        is_marketing=flag("is_marketing"),
        is_lead_gen=flag("is_lead_gen"),
        is_interview_drill=flag("is_interview_drill"),
        official_account_hint=flag("official_account_hint"),
        topic=topic,
        reason=truncate_reason(data.get("reason")),
    )


# --------------------------------------------------------------------------- LLM 调用


def _clip(value: object, limit: int) -> str:
    return value.strip()[:limit] if isinstance(value, str) else ""


def build_messages(
    *,
    site: str,
    title: str,
    body: str,
    author: str | None = None,
    account_info: str | Mapping[str, Any] | None = None,
    excerpt_chars: int = BODY_EXCERPT_CHARS,
) -> list[dict[str, Any]]:
    """系统提示词 + 一条用户消息（来源站点、标题、作者与账号信息、正文节选）。"""
    if isinstance(account_info, Mapping):
        account_text = json.dumps(dict(account_info), ensure_ascii=False, default=str)
    else:
        account_text = account_info or ""
    content = (
        f"来源站点：{_clip(site, FIELD_MAX_CHARS)}\n"
        f"标题：{_clip(title, FIELD_MAX_CHARS)}\n"
        f"作者：{_clip(author, FIELD_MAX_CHARS) or '未知'}\n"
        f"账号信息：{_clip(account_text, FIELD_MAX_CHARS) or '无'}\n"
        f"正文节选：\n{_clip(body, excerpt_chars)}"
    )
    return [
        {"role": "system", "content": get_content_filter_prompt()},
        {"role": "user", "content": content},
    ]


async def filter_and_classify(
    llm: FilterLLM,
    *,
    source_kind: SourceKind | str,
    site: str,
    title: str,
    body: str,
    author: str | None = None,
    account_info: str | Mapping[str, Any] | None = None,
    adapter_official: bool | None = None,
    timeout: float = FILTER_TIMEOUT,
) -> FilterClassifyResult:
    """对一篇文章执行单次 LLM 调用并在代码中完成过滤与分类判定。

    调用失败（含 ``timeout`` 秒超时，按 ``LLMClient.complete`` 内置的指数退避重试后仍失败）或输出无法解析时，
    返回丢弃类别"过滤失败"的结果，不抛出业务异常；任务被取消时照常向上传播。
    """
    kind = SourceKind(source_kind)
    messages = build_messages(site=site, title=title, body=body, author=author, account_info=account_info)
    try:
        raw = await llm.complete(
            messages,
            timeout=timeout,
            json_mode=True,
            temperature=0,
            max_tokens=FILTER_MAX_TOKENS,
            call_type="content_filter",
        )
    except LLMError as err:
        return failure_result(f"过滤失败：{err.display_category}")
    except Exception as exc:  # CancelledError 不在此列
        logger.warning("内容过滤调用异常：%s", exc.__class__.__name__)
        return failure_result(f"过滤失败：{exc.__class__.__name__}")
    try:
        signals = parse_signals(raw)
    except FilterParseError as exc:
        logger.warning("内容过滤输出无法解析：%s", exc)
        return failure_result("过滤失败：输出无法解析")
    return combine(kind, signals, adapter_official)
