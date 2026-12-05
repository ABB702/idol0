"""属性测试：评测输出解析的合法性与规范化（Property 39，需求 17.4、17.5、18.1、18.2、18.5）。

采用"构造法"：先生成 12 个字段各自的 JSON 原始记号（token）及其期望值，再按随机噪声
（首尾空白、单层代码块、额外字段、字段顺序、变异）渲染成输出文本。期望的接受/拒绝结论、
失败类别和规范化后的值全部由生成时的构造信息直接给出（整数 / Fraction 运算），
不调用被测的 ``parse_validate`` 或其内部辅助函数作为预言。

实现相关的约定（测试中明确）：
- ``NaN`` / ``Infinity`` / ``-Infinity`` 在 JSON 层即被拒绝，类别为 ``invalid_json``；
- 理由非字符串（数字 / 布尔 / null / 数组 / 对象）为 ``field_type``，
  去首尾空白后为空或超过 500 字符为 ``reason_invalid``；
- 分数越界按"舍入前"的原值判断（1.004 与 -0.001 都越界，不会被舍入"救回"）；
- 多处违规时按 invalid_json > missing_field > field_type > score_out_of_range > reason_invalid
  的顺序只报第一个类别。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from math import floor

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from app.agents.eval_parse import EvalParseError, parse_validate

# ---------------------------------------------------------------- 预言用常量（独立于实现）

SCORE_KEYS = (
    "correctness",
    "groundedness",
    "relevance",
    "completeness",
    "unsupported_claim",
    "conflict_disclosure",
)
REASON_KEYS = tuple(k + "_reason" for k in SCORE_KEYS)
ALL_KEYS = tuple(k for s in SCORE_KEYS for k in (s, s + "_reason"))

# 类别优先级：越靠前越先被报告
PRIORITY = ("invalid_json", "missing_field", "field_type", "score_out_of_range", "reason_invalid")

# 会被 str.strip() 去掉的空白（含全角空格、不换行空格）
WS_CHARS = [" ", "\t", "\n", "\r", "\u3000", "\xa0", "\u2003"]
# 非空白字符：排除控制字符、代理项与所有分隔符类别
_nonws_char = st.characters(blacklist_categories=("Cc", "Cs", "Zs", "Zl", "Zp"))
_any_reason_char = st.one_of(_nonws_char, st.sampled_from(WS_CHARS))

SETTINGS = settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

# ---------------------------------------------------------------- 分数 token 策略


def _dec_str(n: int, k: int) -> str:
    """把 n / 10**k 渲染为十进制文本（只用整数运算）。k == 0 时为整数文本。"""
    if k == 0:
        return str(n)
    int_part, frac = divmod(n, 10**k)
    return f"{int_part}.{frac:0{k}d}"


def _half_up_cents(n: int, k: int) -> int:
    """n / 10**k 乘 100 后四舍五入（半入）为整数分。"""
    return floor(Fraction(n, 10**k) * 100 + Fraction(1, 2))


@st.composite
def _valid_score(draw: st.DrawFn) -> tuple[str, Decimal]:
    """返回 (JSON 数值文本, 期望的两位小数)。"""
    kind = draw(st.sampled_from(["gen", "gen", "gen", "special"]))
    if kind == "special":
        token, cents = draw(
            st.sampled_from(
                [
                    ("0", 0),
                    ("1", 100),
                    ("0.0", 0),
                    ("1.0", 100),
                    ("1.00", 100),
                    ("-0", 0),
                    ("-0.0", 0),
                    ("0.855", 86),
                    ("0.005", 1),
                    ("0.004", 0),
                    ("0.995", 100),
                    ("0.994999", 99),
                    ("0.125", 13),
                    ("0.135", 14),
                    ("0.5", 50),
                    ("5e-3", 1),
                    ("4e-3", 0),
                    ("1E0", 100),
                    ("1.0e0", 100),
                    ("0e0", 0),
                ]
            )
        )
        return token, Decimal(cents) / 100
    k = draw(st.integers(0, 6))
    n = draw(st.integers(0, 10**k))
    return _dec_str(n, k), Decimal(_half_up_cents(n, k)) / 100


@st.composite
def _out_of_range_score(draw: st.DrawFn) -> str:
    kind = draw(st.sampled_from(["fixed", "high", "low"]))
    if kind == "fixed":
        return draw(
            st.sampled_from(
                ["1.004", "-0.001", "1.001", "1.0000001", "2", "-1", "100", "1e2", "-1e-3", "1e400", "-1e400"]
            )
        )
    k = draw(st.integers(0, 6))
    if kind == "high":
        return _dec_str(draw(st.integers(10**k + 1, 3 * 10**k + 5)), k)
    return "-" + _dec_str(draw(st.integers(1, 3 * 10**k + 5)), k)


_bad_type_score = st.sampled_from(['"0.5"', '"1"', '"abc"', '""', "true", "false", "null", "[]", "[0.5]", "{}"])
_bad_type_reason = st.sampled_from(["123", "0", "1.5", "null", "true", "false", "[]", '["x"]', "{}"])
_nan_score = st.sampled_from(["NaN", "Infinity", "-Infinity"])

# ---------------------------------------------------------------- 理由 token 策略


@st.composite
def _reason_core(draw: st.DrawFn, n: int) -> str:
    """长度恰为 n（码点数）、首尾均为非空白字符的字符串；中间允许任意字符含空白。"""
    first = draw(_nonws_char)
    if n == 1:
        return first
    mid_len = n - 2
    mid = draw(st.text(alphabet=_any_reason_char, max_size=min(mid_len, 10)))
    mid += draw(_nonws_char) * (mid_len - len(mid))
    return first + mid + draw(_nonws_char)


_ok_len = st.one_of(st.integers(1, 500), st.sampled_from([1, 2, 3, 499, 500]))
_bad_len = st.one_of(st.integers(501, 700), st.sampled_from([501, 502]))
_pad = st.text(alphabet=st.sampled_from(WS_CHARS), max_size=5)


def _json_text(draw: st.DrawFn, s: str) -> str:
    return json.dumps(s, ensure_ascii=draw(st.booleans()))


@st.composite
def _valid_reason(draw: st.DrawFn) -> tuple[str, str]:
    """返回 (JSON 字符串 token, 期望存储值)。token 中的理由带首尾空白，期望值为去空白后的核心。"""
    core = draw(_reason_core(draw(_ok_len)))
    raw = draw(_pad) + core + draw(_pad)
    return _json_text(draw, raw), core


@st.composite
def _invalid_value_reason(draw: st.DrawFn) -> str:
    """去空白后为空，或核心超过 500 字符的理由 token。"""
    if draw(st.booleans()):
        raw = "".join(draw(st.lists(st.sampled_from(WS_CHARS), max_size=20)))
    else:
        raw = draw(_pad) + draw(_reason_core(draw(_bad_len))) + draw(_pad)
    return _json_text(draw, raw)


# ---------------------------------------------------------------- 整体用例


@dataclass(frozen=True)
class Case:
    text: str
    category: str | None  # None 表示应被接受
    expected: dict[str, Decimal | str] | None  # 被接受时的期望结果


_extra_name = st.sampled_from(["extra", "notes", "overall", "score", "Correctness", "correctness_reason2", "x"])
_json_value = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(-5, 5), st.text(max_size=8)),
    lambda inner: st.one_of(st.lists(inner, max_size=3), st.dictionaries(st.text(max_size=3), inner, max_size=3)),
    max_leaves=6,
)


def _render(draw: st.DrawFn, tokens: dict[str, str]) -> str:
    """把 key -> token 渲染成 JSON 对象文本（顺序随机，可混入额外字段）。"""
    items = list(tokens.items())
    for name in draw(st.lists(_extra_name, max_size=3, unique=True)):
        items.append((name, json.dumps(draw(_json_value))))
    items = draw(st.permutations(items))
    sep = draw(st.sampled_from([", ", ",", ",\n  "]))
    return "{" + sep.join(f"{json.dumps(k)}: {v}" for k, v in items) + "}"


def _wrap(draw: st.DrawFn, body: str) -> str:
    """首尾空白 + 可选单层代码块（```json 或 ```）。"""
    lead = draw(st.text(alphabet=" \t\r\n", max_size=3))
    trail = draw(st.text(alphabet=" \t\r\n", max_size=3))
    style = draw(st.sampled_from(["none", "json", "plain"]))
    if style == "json":
        body = f"```json\n{body}\n```"
    elif style == "plain":
        body = f"```\n{body}\n```"
    return lead + body + trail


@st.composite
def eval_case(draw: st.DrawFn, *, mutate: bool) -> Case:
    """生成评测输出文本及其期望结论。mutate=False 时必为合法输出。"""
    muts = {key: "ok" for key in ALL_KEYS}
    text_mut = "none"
    if mutate:
        if draw(st.booleans()):  # 单一违规
            muts[draw(st.sampled_from(ALL_KEYS))] = draw(st.sampled_from(["missing", "bad_type", "bad_value", "nan"]))
        else:  # 多处违规
            for key in ALL_KEYS:
                muts[key] = draw(
                    st.sampled_from(["ok", "ok", "ok", "ok", "missing", "bad_type", "bad_value", "nan"])
                )
        text_mut = draw(st.sampled_from(["none"] * 6 + ["truncate", "trailing", "prose", "double_fence"]))

    tokens: dict[str, str] = {}
    expected: dict[str, Decimal | str] = {}
    present: set[str] = set()  # 出现过的违规类别
    for key in ALL_KEYS:
        is_score = key in SCORE_KEYS
        m = muts[key]
        if m == "ok":
            if is_score:
                tokens[key], expected[key] = draw(_valid_score())
            else:
                tokens[key], expected[key] = draw(_valid_reason())
        elif m == "missing":
            present.add("missing_field")
        elif m == "bad_type":
            tokens[key] = draw(_bad_type_score if is_score else _bad_type_reason)
            present.add("field_type")
        elif m == "bad_value":
            if is_score:
                tokens[key] = draw(_out_of_range_score())
                present.add("score_out_of_range")
            else:
                tokens[key] = draw(_invalid_value_reason())
                present.add("reason_invalid")
        else:  # nan（仅对分数有意义；理由字段退化为 NaN 记号，同样是非法 JSON）
            tokens[key] = draw(_nan_score)
            present.add("invalid_json")

    body = _render(draw, tokens)
    if text_mut != "none":
        present.add("invalid_json")
        if text_mut == "truncate":
            body = body[:-1]  # 丢掉结尾的 }
        elif text_mut == "trailing":
            body = body + " " + body  # 两个对象
        elif text_mut == "prose":
            body = "评测结果如下：" + body
        else:  # double_fence：双层代码块
            return Case(
                draw(st.sampled_from(["", " ", "\n"])) + f"```json\n```json\n{body}\n```\n```",
                "invalid_json",
                None,
            )

    text = _wrap(draw, body)
    category = next((c for c in PRIORITY if c in present), None)
    return Case(text, category, expected if category is None else None)


# ---------------------------------------------------------------- 属性


# Feature: knowledge-agent-app, Property 39: 评测输出解析的合法性与规范化
@SETTINGS
@given(case=eval_case(mutate=False))
def test_valid_output_is_accepted_and_normalized(case: Case) -> None:
    """合法输出（可带空白、单层代码块、额外字段）被接受；分数半入两位小数，理由去空白，仅 12 个字段。"""
    result = parse_validate(case.text)
    got = result.to_dict()
    assert case.expected is not None
    assert set(got) == set(ALL_KEYS) and len(got) == 12  # 额外字段被丢弃
    for key in ALL_KEYS:
        if key in SCORE_KEYS:
            value = got[key]
            assert isinstance(value, Decimal)
            assert value == case.expected[key]
            assert value.as_tuple().exponent == -2  # 恰好两位小数
            assert Decimal(0) <= value <= Decimal(1)
        else:
            assert got[key] == case.expected[key]  # 去首尾空白后的值
            assert 1 <= len(got[key]) <= 500


# Feature: knowledge-agent-app, Property 39: 评测输出解析的合法性与规范化
@SETTINGS
@given(case=eval_case(mutate=True))
def test_mutated_output_accept_iff_valid_with_first_category(case: Case) -> None:
    """变异输出：当且仅当无违规时接受；否则按优先级只报第一个违规类别。"""
    if case.category is None:
        result = parse_validate(case.text)
        assert case.expected is not None
        assert result.to_dict() == case.expected
        return
    with pytest.raises(EvalParseError) as ei:
        parse_validate(case.text)
    assert ei.value.category == case.category
    assert ei.value.category.value == case.category  # 取值即持久化的 failure_category


_NOT_OBJECT_TEXTS = [
    "",
    "   \n",
    "not json",
    "{",
    '{"correctness": 0.5,}',
    "[]",
    "123",
    '"text"',
    "null",
    "true",
    "```json\n```",
    "```json\n[1, 2]\n```",
]


# Feature: knowledge-agent-app, Property 39: 评测输出解析的合法性与规范化
@SETTINGS
@given(text=st.one_of(st.sampled_from(_NOT_OBJECT_TEXTS), st.text(max_size=60)))
def test_non_json_or_non_object_is_invalid_json(text: str) -> None:
    """非 JSON / 顶层非对象的任意文本一律 invalid_json。"""
    assume("`" not in text or text in _NOT_OBJECT_TEXTS)  # 随机文本避开代码块语法，固定样例保留
    if text not in _NOT_OBJECT_TEXTS:
        try:
            parsed = json.loads(text.strip())
        except ValueError:
            parsed = None
        assume(not isinstance(parsed, dict))
    with pytest.raises(EvalParseError) as ei:
        parse_validate(text)
    assert ei.value.category == "invalid_json"


# ---------------------------------------------------------------- 明确的边界示例


def _doc(**overrides: str) -> str:
    """12 字段齐全的合法文档文本；overrides 以原始 JSON token 覆盖指定字段（值为 None 的不在此处理）。"""
    tokens = {k: ("0.5" if k in SCORE_KEYS else '"理由"') for k in ALL_KEYS}
    tokens.update(overrides)
    return "{" + ", ".join(f"{json.dumps(k)}: {v}" for k, v in tokens.items()) + "}"


# Feature: knowledge-agent-app, Property 39: 评测输出解析的合法性与规范化
@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("0.855", "0.86"),
        ("0.005", "0.01"),
        ("0.004", "0.00"),
        ("0", "0.00"),
        ("1", "1.00"),
        ("1.0", "1.00"),
        ("0.995", "1.00"),
    ],
)
def test_score_rounding_examples(token: str, expected: str) -> None:
    result = parse_validate(_doc(correctness=token))
    assert result.correctness == Decimal(expected)
    assert result.correctness.as_tuple().exponent == -2


# Feature: knowledge-agent-app, Property 39: 评测输出解析的合法性与规范化
@pytest.mark.parametrize(
    ("override", "category"),
    [
        ({"correctness": "1.004"}, "score_out_of_range"),
        ({"correctness": "-0.001"}, "score_out_of_range"),
        ({"correctness": '"0.5"'}, "field_type"),
        ({"correctness": "true"}, "field_type"),
        ({"correctness": "null"}, "field_type"),
        ({"correctness": "NaN"}, "invalid_json"),
        ({"correctness": "Infinity"}, "invalid_json"),
        ({"correctness": "-Infinity"}, "invalid_json"),
        ({"correctness_reason": '""'}, "reason_invalid"),
        ({"correctness_reason": '"   \\n\\t"'}, "reason_invalid"),
        ({"correctness_reason": json.dumps("a" * 501)}, "reason_invalid"),
        ({"correctness_reason": json.dumps(" " + "a" * 501 + " ")}, "reason_invalid"),
        ({"correctness_reason": "123"}, "field_type"),
        ({"correctness_reason": "null"}, "field_type"),
        # 多处违规：只报第一个类别
        ({"correctness": "1.004", "relevance_reason": '""'}, "score_out_of_range"),
        ({"correctness": '"0.5"', "relevance": "2", "relevance_reason": '""'}, "field_type"),
        ({"correctness": "NaN", "relevance": '"x"'}, "invalid_json"),
    ],
)
def test_violation_examples(override: dict[str, str], category: str) -> None:
    with pytest.raises(EvalParseError) as ei:
        parse_validate(_doc(**override))
    assert ei.value.category == category


# Feature: knowledge-agent-app, Property 39: 评测输出解析的合法性与规范化
def test_reason_length_boundary_and_trim() -> None:
    result = parse_validate(_doc(correctness_reason=json.dumps("  " + "字" * 500 + "\n")))
    assert result.correctness_reason == "字" * 500
    result = parse_validate(_doc(correctness_reason=json.dumps(" x ")))
    assert result.correctness_reason == "x"


# Feature: knowledge-agent-app, Property 39: 评测输出解析的合法性与规范化
def test_missing_field_and_non_string_input() -> None:
    doc = json.loads(_doc())
    del doc["groundedness_reason"]
    with pytest.raises(EvalParseError) as ei:
        parse_validate(json.dumps(doc))
    assert ei.value.category == "missing_field"
    with pytest.raises(EvalParseError) as ei2:
        parse_validate(None)  # type: ignore[arg-type]
    assert ei2.value.category == "invalid_json"
