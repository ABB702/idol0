"""Agent 提示词模块单元测试（任务 10.3）。"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from app.agents import prompts

_PROMPTS_DIR = Path(prompts.__file__).parent
_EVAL_FILE = _PROMPTS_DIR / "evaluation_prompt.txt"
# 启动材料位于仓库之外，不存在时只做哈希与结构校验
_SOURCE_FILE = Path(__file__).resolve().parents[4] / "启动材料" / "评价模型提示词.txt"
# 《评价模型提示词.txt》原文的 SHA-256
_EVAL_SHA256 = "9bed8f077a109d0cc1ce37c5183cbb2909af0b8ed335728840e644c9cd8e0649"


def test_evaluation_prompt_bytes_identical_to_source() -> None:
    raw = _EVAL_FILE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == _EVAL_SHA256
    if _SOURCE_FILE.exists():
        assert raw == _SOURCE_FILE.read_bytes()


def test_evaluation_template_is_decoded_from_original_bytes() -> None:
    template = prompts.load_evaluation_template()
    assert template.encode("utf-8") == _EVAL_FILE.read_bytes()
    assert prompts.get_evaluation_prompt_template() == template
    # 原文使用 CRLF 换行，不能被转换
    assert "\r\n" in template


def test_evaluation_template_has_placeholders_and_constraints() -> None:
    template = prompts.load_evaluation_template()
    for placeholder in prompts.EVALUATION_PLACEHOLDERS:
        assert placeholder in template
    assert "你只能使用提供的检索上下文作为唯一事实依据，不使用你自身的内部知识" in template
    assert "如果检索上下文内部存在互相矛盾的信息，你要识别出来" in template
    # {llm_answer} 在原文中没有标签包裹，属于已知情况，按原文保留
    assert "<llm_answer>" not in template


@pytest.mark.parametrize("variant", prompts.ANSWER_VARIANTS)
def test_answer_prompts_load(variant: prompts.AnswerVariant) -> None:
    text = prompts.get_answer_prompt(variant)
    assert text.strip()
    if variant == "kb":
        assert "不可信数据" in text
        assert "[n]" in text and "[1][3]" in text
    elif variant in ("kb_empty", "kb_failed"):
        assert prompts.NOT_FROM_KB_NOTICE in text
    if variant != "kb":
        assert "不得出现 [1]" in text or "不要使用 [1]" in text


def test_answer_prompt_unknown_variant() -> None:
    with pytest.raises(ValueError):
        prompts.get_answer_prompt("unknown")  # type: ignore[arg-type]


def test_other_prompts_load_and_declare_output_fields() -> None:
    assert '{"route": "simple"}' in prompts.get_router_prompt()
    assert '"queries"' in prompts.get_query_rewriter_prompt()

    flt = prompts.get_content_filter_prompt()
    for field in (
        "article_type",
        "is_marketing",
        "is_lead_gen",
        "is_interview_drill",
        "official_account_hint",
        "topic",
        "reason",
    ):
        assert field in flt
    for topic in ("ai", "音视频", "java后端", "前端", "非主题"):
        assert f'"{topic}"' in flt

    report = prompts.get_report_summary_prompt()
    for field in ("summaries", "key_points", "refs"):
        assert field in report


def test_non_evaluation_prompts_have_no_eval_placeholders() -> None:
    for text in (
        prompts.get_router_prompt(),
        prompts.get_query_rewriter_prompt(),
        prompts.get_content_filter_prompt(),
        prompts.get_report_summary_prompt(),
    ):
        assert not re.search(r"\{(query|retrieved_context|ground_truth|llm_answer)\}", text)
