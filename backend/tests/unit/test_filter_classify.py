"""内容过滤与主题分类的单元测试（需求 15.1–15.3、15.6–15.8、14.3、14.4）。"""

from __future__ import annotations

import asyncio
import json

import pytest

from app.llm.errors import LLMError, LLMErrorKind
from app.update.filter_classify import (
    CATEGORY_FILTER_FAILED,
    CATEGORY_INTERVIEW_DRILL,
    CATEGORY_LEAD_GEN,
    CATEGORY_MARKETING,
    CATEGORY_NON_TOPIC,
    CATEGORY_UNFIT_TYPE,
    ArticleType,
    FilterParseError,
    FilterSignals,
    SourceKind,
    decide_filter,
    filter_and_classify,
    parse_signals,
)

DB_CATEGORIES = {
    "非白名单", "非主题", "营销广告", "引流课程", "面试刷题水文", "不符合收录类型",
    "重复", "超出配额", "过滤失败", "抓取失败", "解析失败", "入库失败",
}  # fmt: skip


def sig(**kw) -> FilterSignals:
    base = dict(
        article_type=ArticleType.PRACTICE,
        is_marketing=False,
        is_lead_gen=False,
        is_interview_drill=False,
        official_account_hint=False,
        topic="ai",
        reason="理由",
    )
    base.update(kw)
    return FilterSignals(**base)


def test_discard_priority_marketing_over_lead_gen_over_drill() -> None:
    d = decide_filter(SourceKind.COMMUNITY, sig(is_marketing=True, is_lead_gen=True, is_interview_drill=True))
    assert (d.keep, d.discard_category) == (False, CATEGORY_MARKETING)
    d = decide_filter(SourceKind.TECH_TEAM, sig(is_lead_gen=True, is_interview_drill=True))
    assert d.discard_category == CATEGORY_LEAD_GEN
    d = decide_filter(SourceKind.TECH_TEAM, sig(is_interview_drill=True))
    assert d.discard_category == CATEGORY_INTERVIEW_DRILL


def test_community_requires_type_and_non_official() -> None:
    assert decide_filter(SourceKind.COMMUNITY, sig()).keep
    d = decide_filter(SourceKind.COMMUNITY, sig(article_type=ArticleType.OTHER))
    assert d.discard_category == CATEGORY_UNFIT_TYPE
    assert decide_filter(SourceKind.COMMUNITY, sig(), adapter_official=True).discard_category == CATEGORY_UNFIT_TYPE
    assert (
        decide_filter(SourceKind.COMMUNITY, sig(official_account_hint=True)).discard_category == CATEGORY_UNFIT_TYPE
    )


def test_tech_team_ignores_type_and_account() -> None:
    d = decide_filter(
        SourceKind.TECH_TEAM, sig(article_type=ArticleType.OTHER, official_account_hint=True), adapter_official=True
    )
    assert d.keep and d.discard_category is None


def test_reason_truncated_to_100() -> None:
    d = decide_filter(SourceKind.TECH_TEAM, sig(reason="长" * 300))
    assert len(d.reason) == 100


class FakeLLM:
    def __init__(self, result: object) -> None:
        self.result = result
        self.calls = 0

    async def complete(self, messages, **kwargs) -> str:
        self.calls += 1
        if isinstance(self.result, BaseException):
            raise self.result
        assert kwargs["json_mode"] is True and kwargs["timeout"] == 30.0
        return self.result  # type: ignore[return-value]


def run(llm: FakeLLM, **kw):
    args = dict(source_kind=SourceKind.COMMUNITY, site="juejin.cn", title="t", body="b")
    args.update(kw)
    return asyncio.run(filter_and_classify(llm, **args))


def payload(**kw) -> str:
    data = {
        "article_type": "practice", "is_marketing": False, "is_lead_gen": False,
        "is_interview_drill": False, "official_account_hint": False, "topic": "前端", "reason": "ok",
    }  # fmt: skip
    data.update(kw)
    return json.dumps(data, ensure_ascii=False)


def test_keep_with_topic() -> None:
    r = run(FakeLLM(payload()))
    assert r.keep and r.topic == "前端" and r.discard_category is None


def test_discard_category_beats_non_topic() -> None:
    r = run(FakeLLM(payload(topic="非主题", is_marketing=True)))
    assert r.discard_category == CATEGORY_MARKETING


def test_non_topic_discarded_after_passing_filter() -> None:
    r = run(FakeLLM(payload(topic="非主题")))
    assert not r.keep and r.discard_category == CATEGORY_NON_TOPIC


def test_llm_error_and_bad_output_give_filter_failed() -> None:
    r = run(FakeLLM(LLMError(LLMErrorKind.TIMEOUT, "请求超时")))
    assert r.discard_category == CATEGORY_FILTER_FAILED and not r.keep
    r = run(FakeLLM("not json"))
    assert r.discard_category == CATEGORY_FILTER_FAILED


def test_parse_rejects_invalid_fields() -> None:
    with pytest.raises(FilterParseError):
        parse_signals(payload(topic="其他"))
    with pytest.raises(FilterParseError):
        parse_signals(payload(is_marketing="false"))
    assert parse_signals("```json\n" + payload() + "\n```").topic == "前端"


def test_categories_within_db_check() -> None:
    for c in (
        CATEGORY_MARKETING, CATEGORY_LEAD_GEN, CATEGORY_INTERVIEW_DRILL,
        CATEGORY_UNFIT_TYPE, CATEGORY_NON_TOPIC, CATEGORY_FILTER_FAILED,
    ):  # fmt: skip
        assert c in DB_CATEGORIES
