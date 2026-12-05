"""Property 42：空检索上下文时冲突披露满分。

**Validates: Requirements 17.7**
"""

from __future__ import annotations

import dataclasses
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from app.agents.eval_parse import (
    REASON_FIELDS,
    SCORE_FIELDS,
    EvaluationResult,
    apply_conflict_rule,
)

_PBT = settings(max_examples=100, deadline=None)

_ONE = Decimal("1.00")

# ---------- 生成器 ----------

_score = st.integers(min_value=0, max_value=100).map(lambda n: Decimal(n) / Decimal(100))
_reason = st.text(min_size=1, max_size=50).filter(lambda s: s.strip() != "")


@st.composite
def _results(draw: st.DrawFn) -> EvaluationResult:
    kwargs: dict[str, Decimal | str] = {}
    for name in SCORE_FIELDS:
        kwargs[name] = draw(_score).quantize(Decimal("0.01"))
    for name in REASON_FIELDS:
        kwargs[name] = draw(_reason)
    return EvaluationResult(**kwargs)  # type: ignore[arg-type]


_WS_CHARS = " \t\n\r\x0b\x0c\u3000\u2003\u00a0"
_blank = st.text(alphabet=_WS_CHARS, max_size=20)

# 含非空白字符的片段
_non_blank = st.text(min_size=1, max_size=30).filter(lambda s: s.strip() != "")

_empty_context = st.one_of(
    st.none(),
    st.just(""),
    _blank,
    st.just([]),
    st.lists(_blank, max_size=6),
    st.lists(_blank, max_size=6).map(tuple),
)

_non_empty_str = st.builds(lambda a, b, c: a + b + c, _blank, _non_blank, _blank)
_non_empty_list = st.builds(
    lambda pre, mid, post: [*pre, mid, *post],
    st.lists(_blank | _non_blank, max_size=3),
    _non_blank,
    st.lists(_blank | _non_blank, max_size=3),
)
_non_empty_context = st.one_of(_non_empty_str, _non_empty_list)


def _others(r: EvaluationResult) -> dict[str, Decimal | str]:
    return {k: v for k, v in r.to_dict().items() if k != "conflict_disclosure"}


# Feature: knowledge-agent-app, Property 42: 空检索上下文时冲突披露满分
@_PBT
@given(result=_results(), context=_empty_context)
def test_empty_context_forces_full_conflict_disclosure(result, context):
    original = dataclasses.replace(result)
    out = apply_conflict_rule(result, context)

    # conflict_disclosure 恒为 1.00，无论模型给出什么值
    assert out.conflict_disclosure == _ONE
    # 其余 5 个分数与全部 6 个理由（含 conflict_disclosure_reason）不变
    assert _others(out) == _others(result)
    for name in REASON_FIELDS:
        assert getattr(out, name) == getattr(result, name)
    # 返回新对象，入参未被修改
    assert out is not result
    assert result == original
    # 幂等
    again = apply_conflict_rule(out, context)
    assert again == out
    assert again is not out


# Feature: knowledge-agent-app, Property 42: 空检索上下文时冲突披露满分
@_PBT
@given(result=_results(), context=_non_empty_context)
def test_non_empty_context_returns_same_object(result, context):
    original = dataclasses.replace(result)
    out = apply_conflict_rule(result, context)

    assert out is result
    assert out.conflict_disclosure == original.conflict_disclosure
    assert result == original
    # 幂等
    assert apply_conflict_rule(out, context) is out


# Feature: knowledge-agent-app, Property 42: 空检索上下文时冲突披露满分
def test_input_is_frozen():
    r = EvaluationResult(**{**{n: Decimal("0.50") for n in SCORE_FIELDS}, **{n: "x" for n in REASON_FIELDS}})
    try:
        r.conflict_disclosure = _ONE  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        pass
    else:  # pragma: no cover
        raise AssertionError("EvaluationResult 应为冻结数据类")
    assert apply_conflict_rule(r, None).conflict_disclosure == _ONE
    assert r.conflict_disclosure == Decimal("0.50")
