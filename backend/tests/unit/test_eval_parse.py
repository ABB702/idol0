"""评测输出解析与校验的单元测试（需求 17.5、17.7、18.1、18.2、18.5、18.6）。"""
from __future__ import annotations

import json
from decimal import Decimal

import pytest

from app.agents.eval_parse import (
    REASON_FIELDS,
    SCHEMA_FIELDS,
    SCORE_FIELDS,
    EvalFailureCategory,
    EvalParseError,
    EvaluationResult,
    apply_conflict_rule,
    parse_validate,
    serialize,
)


def _payload(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {}
    for name in SCORE_FIELDS:
        data[name] = 0.5
        data[f"{name}_reason"] = "理由"
    data.update(overrides)
    return data


def _raw(**overrides: object) -> str:
    return json.dumps(_payload(**overrides), ensure_ascii=False)


def _category(raw: str) -> EvalFailureCategory:
    with pytest.raises(EvalParseError) as ei:
        parse_validate(raw)
    return ei.value.category


def test_parses_valid_output() -> None:
    r = parse_validate(_raw(correctness=0.9, relevance=1, completeness=0))
    assert r.correctness == Decimal("0.90")
    assert r.relevance == Decimal("1.00")
    assert r.completeness == Decimal("0.00")
    assert r.correctness_reason == "理由"


def test_strips_whitespace_and_single_fence() -> None:
    body = _raw()
    assert parse_validate(f"\n  {body}  \n") == parse_validate(body)
    assert parse_validate(f"```json\n{body}\n```") == parse_validate(body)
    assert parse_validate(f"  ```\n{body}\n```  ") == parse_validate(body)


def test_double_fence_is_invalid_json() -> None:
    assert _category(f"```\n```json\n{_raw()}\n```\n```") is EvalFailureCategory.INVALID_JSON


@pytest.mark.parametrize("raw", ["", "not json", "[1, 2]", '"x"', "{", _raw() + " " + _raw()])
def test_invalid_json(raw: str) -> None:
    assert _category(raw) is EvalFailureCategory.INVALID_JSON


@pytest.mark.parametrize("const", ["NaN", "Infinity", "-Infinity"])
def test_rejects_nan_infinity(const: str) -> None:
    raw = _raw().replace("0.5", const, 1)
    assert _category(raw) is EvalFailureCategory.INVALID_JSON


@pytest.mark.parametrize("key", SCHEMA_FIELDS)
def test_missing_field(key: str) -> None:
    data = _payload()
    del data[key]
    assert _category(json.dumps(data)) is EvalFailureCategory.MISSING_FIELD


@pytest.mark.parametrize("bad", ["0.5", True, False, None, [0.5], {"v": 1}])
def test_score_type_error(bad: object) -> None:
    assert _category(_raw(groundedness=bad)) is EvalFailureCategory.FIELD_TYPE


@pytest.mark.parametrize("bad", [1, None, ["x"], True])
def test_reason_type_error(bad: object) -> None:
    assert _category(_raw(relevance_reason=bad)) is EvalFailureCategory.FIELD_TYPE


@pytest.mark.parametrize("bad", [-0.01, 1.01, 1.004, 2, -1, 1e9])
def test_score_out_of_range(bad: float) -> None:
    assert _category(_raw(correctness=bad)) is EvalFailureCategory.SCORE_OUT_OF_RANGE


@pytest.mark.parametrize("bad", ["", "   \n\t", "x" * 501])
def test_reason_empty_or_too_long(bad: str) -> None:
    assert _category(_raw(completeness_reason=bad)) is EvalFailureCategory.REASON_INVALID


def test_reason_boundaries_after_strip() -> None:
    r = parse_validate(_raw(completeness_reason="  " + "x" * 500 + "  ", relevance_reason=" a "))
    assert r.completeness_reason == "x" * 500
    assert r.relevance_reason == "a"


def test_extra_fields_ignored() -> None:
    r = parse_validate(_raw(extra="x", another={"a": 1}))
    assert set(r.to_dict()) == set(SCHEMA_FIELDS)
    assert set(json.loads(serialize(r))) == set(SCHEMA_FIELDS)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("0.855", "0.86"), ("0.854", "0.85"), ("0.005", "0.01"), ("0.994", "0.99"),
     ("0.995", "1.00"), ("1.0", "1.00"), ("0", "0.00"), ("-0.0", "0.00"), ("5e-1", "0.50")],
)
def test_rounding_half_up(text: str, expected: str) -> None:
    raw = _raw().replace("0.5", text, 1)
    assert parse_validate(raw).correctness == Decimal(expected)


def test_serialize_has_twelve_fields_with_two_decimal_numbers() -> None:
    r = parse_validate(_raw(correctness=0.855, groundedness=1, relevance=0))
    text = serialize(r)
    assert list(json.loads(text)) == list(SCHEMA_FIELDS)
    assert '"correctness": 0.86' in text
    assert '"groundedness": 1.00' in text
    assert '"relevance": 0.00' in text
    for name in SCORE_FIELDS:
        assert isinstance(json.loads(text)[name], (int, float))
    for key in REASON_FIELDS:
        assert isinstance(json.loads(text)[key], str)


def test_round_trip_equal() -> None:
    r = parse_validate(_raw(correctness=0.855, unsupported_claim=0.07, correctness_reason='含"引号"\n与中文'))
    assert parse_validate(serialize(r)) == r


def test_apply_conflict_rule() -> None:
    r = parse_validate(_raw(conflict_disclosure=0.2))
    for empty in (None, "", "  \n", [], ["", " "]):
        out = apply_conflict_rule(r, empty)
        assert out.conflict_disclosure == Decimal("1.00")
        assert out.correctness == r.correctness
        assert out.conflict_disclosure_reason == r.conflict_disclosure_reason
    assert r.conflict_disclosure == Decimal("0.20")  # 原对象不变
    assert apply_conflict_rule(r, "有内容") is r
    assert apply_conflict_rule(r, ["a"]) is r


def test_result_is_frozen() -> None:
    r = parse_validate(_raw())
    assert isinstance(r, EvaluationResult)
    with pytest.raises(AttributeError):
        r.correctness = Decimal(0)  # type: ignore[misc]
