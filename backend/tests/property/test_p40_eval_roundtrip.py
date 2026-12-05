"""属性测试：评测结果序列化往返（Property 40）。

**Validates: Requirements 18.6**
"""

from __future__ import annotations

import json
import re
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from app.agents.eval_parse import (
    REASON_FIELDS,
    SCHEMA_FIELDS,
    SCORE_FIELDS,
    EvaluationResult,
    parse_validate,
    serialize,
)

# 评测提示词 schema 的 12 个字段名（硬编码，独立于被测模块的常量）
EXPECTED_KEYS = [
    "correctness",
    "correctness_reason",
    "groundedness",
    "groundedness_reason",
    "relevance",
    "relevance_reason",
    "completeness",
    "completeness_reason",
    "unsupported_claim",
    "unsupported_claim_reason",
    "conflict_disclosure",
    "conflict_disclosure_reason",
]

_scores = st.integers(min_value=0, max_value=100).map(
    lambda n: Decimal(f"{n // 100}.{n % 100:02d}")
)

# 不含代理字符（无法编码为 UTF-8），含 ASCII 控制字符、引号、反斜杠、换行、中文、emoji
_chars = st.one_of(
    st.characters(blacklist_categories=("Cs",)),
    st.sampled_from(['"', "\\", "\n", "\r", "\t", "\x00", "\x1f", "中", "文", "😀", "/", "'", " "]),
)
_edge_chars = _chars.filter(lambda c: c == c.strip())


@st.composite
def _reasons(draw: st.DrawFn) -> str:
    """1–500 字符、首尾无空白（按 str.strip 判定）的理由。"""
    length = draw(st.integers(min_value=1, max_value=500))
    if length == 1:
        return draw(_edge_chars)
    head = draw(_edge_chars)
    tail = draw(_edge_chars)
    middle = draw(st.text(alphabet=_chars, min_size=length - 2, max_size=length - 2))
    return head + middle + tail


@st.composite
def _results(draw: st.DrawFn) -> EvaluationResult:
    kwargs: dict[str, Decimal | str] = {}
    for name in SCORE_FIELDS:
        kwargs[name] = draw(_scores)
        kwargs[f"{name}_reason"] = draw(_reasons())
    return EvaluationResult(**kwargs)  # type: ignore[arg-type]


def _field_values(r: EvaluationResult) -> list[Decimal | str]:
    return [getattr(r, k) for k in EXPECTED_KEYS]


# Feature: knowledge-agent-app, Property 40: 评测结果序列化往返
@settings(max_examples=200, deadline=None)
@given(r=_results())
def test_serialize_parse_roundtrip(r: EvaluationResult) -> None:
    """parse_validate(serialize(r)) == r，12 个字段值逐一相等。"""
    parsed = parse_validate(serialize(r))
    assert parsed == r
    for key in EXPECTED_KEYS:
        assert getattr(parsed, key) == getattr(r, key), key
    # 分数保持两位小数
    for name in SCORE_FIELDS:
        assert str(getattr(parsed, name)) == str(getattr(r, name))


# Feature: knowledge-agent-app, Property 40: 评测结果序列化往返
@settings(max_examples=200, deadline=None)
@given(r=_results())
def test_serialized_shape_matches_schema(r: EvaluationResult) -> None:
    """输出恰为 12 个字段的 JSON 对象；分数为两位小数数值，理由为字符串。"""
    assert tuple(EXPECTED_KEYS) == SCHEMA_FIELDS
    text = serialize(r)

    # 以字符串形式取回数值词法，确认两位小数
    raw = json.loads(text, parse_float=str, parse_int=str)
    assert isinstance(raw, dict)
    assert list(raw.keys()) == EXPECTED_KEYS
    assert len(raw) == 12
    for name in SCORE_FIELDS:
        token = raw[name]
        assert isinstance(token, str) and re.fullmatch(r"[01]\.\d{2}", token), token
        assert Decimal(token) == getattr(r, name)
        assert re.search(rf'"{name}": {re.escape(token)}(?=[,}}])', text)
    for key in REASON_FIELDS:
        assert isinstance(json.loads(text)[key], str)
        assert json.loads(text)[key] == getattr(r, key)


# Feature: knowledge-agent-app, Property 40: 评测结果序列化往返
@settings(max_examples=200, deadline=None)
@given(r=_results())
def test_serialize_is_deterministic_and_idempotent(r: EvaluationResult) -> None:
    """序列化确定且幂等：serialize(parse(serialize(r))) == serialize(r)。"""
    text = serialize(r)
    assert serialize(r) == text
    assert serialize(parse_validate(text)) == text


# Feature: knowledge-agent-app, Property 40: 评测结果序列化往返
@settings(max_examples=200, deadline=None)
@given(r=_results(), lang=st.sampled_from(["", "json", "JSON"]))
def test_roundtrip_survives_code_fence(r: EvaluationResult, lang: str) -> None:
    """序列化结果被 Markdown 代码块包裹后，解析结果不变。"""
    text = serialize(r)
    wrapped = f"```{lang}\n{text}\n```"
    assert parse_validate(wrapped) == r
    assert parse_validate(f"\n  {wrapped}\n") == r


def test_boundary_scores_text_form() -> None:
    """边界分数的文本形式为 0.00 / 1.00 / 0.86。"""
    vals = [Decimal("0.00"), Decimal("1.00"), Decimal("0.86")] * 2
    kwargs: dict[str, Decimal | str] = {}
    for name, v in zip(SCORE_FIELDS, vals, strict=True):
        kwargs[name] = v
        kwargs[f"{name}_reason"] = "理由 \"引号\" \\ 反斜杠\n换行 😀"
    r = EvaluationResult(**kwargs)  # type: ignore[arg-type]
    text = serialize(r)
    assert '"correctness": 0.00,' in text
    assert '"groundedness": 1.00,' in text
    assert '"relevance": 0.86,' in text
    assert parse_validate(text) == r
