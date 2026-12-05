"""属性测试：消息与标题长度边界（Property 4）。

**Validates: Requirements 3.5, 3.10**

预言函数 ``oracle`` 独立于被测代码：自行维护 Unicode 空白码点集合并手工去除首尾空白，
不调用 ``str.strip``，也不引用被测模块中的常量。
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.agents.validation import (
    ContentValidationError,
    validate_message,
    validate_title,
)

# ---------------------------------------------------------------------------
# 预言：独立实现
# ---------------------------------------------------------------------------

# Python ``str.strip()`` 认定的 Unicode 空白码点（显式枚举）
WS_CHARS = (
    "\t\n\x0b\x0c\r"  # 常见 ASCII 空白
    "\x1c\x1d\x1e\x1f"  # 文件 / 组 / 记录 / 单元分隔符
    " \x85\xa0"  # 空格、NEL、NBSP
    "\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)
WS_SET = frozenset(WS_CHARS)

MSG_MAX = 8000
TITLE_MAX = 50

FIELDS: dict[str, tuple[Callable[[str], str], int]] = {
    "message": (validate_message, MSG_MAX),
    "title": (validate_title, TITLE_MAX),
}


def oracle_strip(s: str) -> str:
    start, end = 0, len(s)
    while start < end and s[start] in WS_SET:
        start += 1
    while end > start and s[end - 1] in WS_SET:
        end -= 1
    return s[start:end]


def oracle(s: str, max_len: int) -> tuple[str, str | None, int]:
    """返回 (去空白文本, 拒绝原因或 None, 码点数)。"""
    core = oracle_strip(s)
    n = len(core)
    if n < 1:
        return core, "empty", n
    if n > max_len:
        return core, "too_long", n
    return core, None, n


# ---------------------------------------------------------------------------
# 策略
# ---------------------------------------------------------------------------

_nonws_char = st.characters(exclude_categories=("Cs",), exclude_characters=WS_CHARS)
# 码点计数的典型对象：emoji（非 BMP）、全角字符、组合附加符号、CJK
_special_units = st.sampled_from(
    ["😀", "👍", "🎉", "𠮷", "Ａ", "１", "，", "中", "文", "\u0301", "\u0308", "e\u0301", "👨‍👩‍👧"]
)
_pattern = st.lists(st.one_of(_nonws_char, _special_units), min_size=1, max_size=6).map("".join)
_padding = st.text(alphabet=WS_CHARS, max_size=8)


@st.composite
def core_of_length(draw: st.DrawFn, n: int) -> str:
    """生成码点数恰为 n 且首尾均非空白的文本（n >= 2 时中间可含空白）。"""
    if n == 0:
        return ""
    unit = draw(_pattern)
    # 以码点为单位重复并截断到恰好 n 个码点
    text = (unit * (n // len(unit) + 1))[:n]
    if n >= 3 and draw(st.booleans()):
        # 在中间位置插入内部空白（替换，保持长度不变）
        i = draw(st.integers(min_value=1, max_value=n - 2))
        text = text[:i] + draw(st.sampled_from(list(WS_CHARS))) + text[i + 1 :]
    # 首尾必须非空白
    first = draw(_nonws_char)
    last = draw(_nonws_char)
    if n == 1:
        return first
    return first + text[1:-1] + last


def _lengths(max_len: int) -> st.SearchStrategy[int]:
    # 小范围覆盖 0..max_len+5 全部边界附近，外加远端取值
    return st.one_of(
        st.integers(min_value=0, max_value=6),
        st.integers(min_value=max_len - 5, max_value=max_len + 5),
        st.integers(min_value=0, max_value=max_len + 20),
    )


@st.composite
def padded_case(draw: st.DrawFn, max_len: int) -> tuple[str, str, str, str, int]:
    n = draw(_lengths(max_len))
    core = draw(core_of_length(n))
    left, right = draw(_padding), draw(_padding)
    return left + core + right, core, left, right, n


# 任意文本：偏重空白与特殊字符，用于对照预言
_wild_text = st.text(
    alphabet=st.one_of(
        _nonws_char,
        st.sampled_from(list(WS_CHARS)),
        st.sampled_from(["😀", "𠮷", "Ａ", "中", "\u0301", "\u200d"]),
    ),
    max_size=80,
)


def _call(fn: Callable[[str], str], s: str) -> tuple[str | None, ContentValidationError | None]:
    try:
        return fn(s), None
    except ContentValidationError as exc:
        return None, exc


# ---------------------------------------------------------------------------
# 属性
# ---------------------------------------------------------------------------


# Feature: knowledge-agent-app, Property 4: 消息与标题长度边界
@settings(max_examples=200, deadline=None)
@given(case=padded_case(MSG_MAX))
def test_message_accept_iff_stripped_length_in_range(case: tuple[str, str, str, str, int]) -> None:
    value, core, _l, _r, n = case
    assert len(core) == n
    result, err = _call(validate_message, value)
    exp_core, exp_reason, exp_len = oracle(value, MSG_MAX)
    assert exp_core == core
    if exp_reason is None:
        assert err is None
        assert result == core
    else:
        assert result is None and err is not None
        assert err.reason == exp_reason
        assert err.field == "message"
        assert err.length == exp_len
        assert err.max_length == MSG_MAX


# Feature: knowledge-agent-app, Property 4: 消息与标题长度边界
@settings(max_examples=200, deadline=None)
@given(case=padded_case(TITLE_MAX))
def test_title_accept_iff_stripped_length_in_range(case: tuple[str, str, str, str, int]) -> None:
    value, core, _l, _r, n = case
    assert len(core) == n
    result, err = _call(validate_title, value)
    exp_core, exp_reason, exp_len = oracle(value, TITLE_MAX)
    assert exp_core == core
    if exp_reason is None:
        assert err is None
        assert result == core
    else:
        assert result is None and err is not None
        assert err.reason == exp_reason
        assert err.field == "title"
        assert err.length == exp_len
        assert err.max_length == TITLE_MAX


# Feature: knowledge-agent-app, Property 4: 消息与标题长度边界
@settings(max_examples=300, deadline=None)
@given(value=_wild_text, field=st.sampled_from(sorted(FIELDS)))
def test_arbitrary_text_matches_oracle(value: str, field: str) -> None:
    fn, max_len = FIELDS[field]
    exp_core, exp_reason, exp_len = oracle(value, max_len)
    result, err = _call(fn, value)
    if exp_reason is None:
        assert err is None and result == exp_core
        # 内部空白原样保留
        assert result is not None and len(result) == exp_len
    else:
        assert err is not None and result is None
        assert (err.reason, err.field, err.length, err.max_length) == (
            exp_reason,
            field,
            exp_len,
            max_len,
        )


# Feature: knowledge-agent-app, Property 4: 消息与标题长度边界
@settings(max_examples=200, deadline=None)
@given(
    data=st.data(),
    field=st.sampled_from(sorted(FIELDS)),
    pads=st.tuples(_padding, _padding, _padding, _padding),
)
def test_surrounding_whitespace_does_not_change_outcome(
    data: st.DataObject, field: str, pads: tuple[str, str, str, str]
) -> None:
    fn, max_len = FIELDS[field]
    n = data.draw(_lengths(max_len))
    core = data.draw(core_of_length(n))
    base = pads[0] + core + pads[1]
    other = pads[2] + core + pads[3]
    r1, e1 = _call(fn, base)
    r2, e2 = _call(fn, other)
    assert r1 == r2
    assert (e1 is None) == (e2 is None)
    if e1 is not None and e2 is not None:
        assert (e1.reason, e1.field, e1.length, e1.max_length) == (
            e2.reason,
            e2.field,
            e2.length,
            e2.max_length,
        )


# Feature: knowledge-agent-app, Property 4: 消息与标题长度边界
@settings(max_examples=200, deadline=None)
@given(
    field=st.sampled_from(sorted(FIELDS)),
    left=_nonws_char,
    right=_nonws_char,
    inner=st.text(alphabet=st.one_of(_nonws_char, st.sampled_from(list(WS_CHARS))), max_size=30),
    pads=st.tuples(_padding, _padding),
)
def test_internal_whitespace_preserved(
    field: str, left: str, right: str, inner: str, pads: tuple[str, str]
) -> None:
    fn, _max = FIELDS[field]
    core = left + inner + right
    assert fn(pads[0] + core + pads[1]) == core


# Feature: knowledge-agent-app, Property 4: 消息与标题长度边界
@settings(max_examples=100, deadline=None)
@given(
    field=st.sampled_from(sorted(FIELDS)),
    unit=st.sampled_from(["😀", "𠮷", "Ａ", "中", "e\u0301", "👨‍👩‍👧", "\u0301"]),
    delta=st.integers(min_value=-2, max_value=2),
    pads=st.tuples(_padding, _padding),
)
def test_length_counts_code_points(
    field: str, unit: str, delta: int, pads: tuple[str, str]
) -> None:
    """emoji / 全角 / 组合字符按码点计：构造恰好 max+delta 个码点的文本。"""
    fn, max_len = FIELDS[field]
    unit_len = len(unit)  # 码点数（Python str 即码点序列）
    target = max_len + delta
    text = (unit * (target // unit_len + 1))[:target]
    # 首个码点若为空白会被去除；本组单元均非空白，组合符 \u0301 也不是空白
    assert len(text) == target
    value = pads[0] + text + pads[1]
    if delta <= 0:
        assert fn(value) == text
    else:
        with pytest.raises(ContentValidationError) as ei:
            fn(value)
        assert ei.value.reason == "too_long"
        assert ei.value.length == target
        assert ei.value.max_length == max_len


# Feature: knowledge-agent-app, Property 4: 消息与标题长度边界
@settings(max_examples=100, deadline=None)
@given(
    field=st.sampled_from(sorted(FIELDS)),
    pads=st.tuples(_padding, _padding),
    ch=_nonws_char,
)
def test_exact_boundaries(field: str, pads: tuple[str, str], ch: str) -> None:
    fn, max_len = FIELDS[field]
    left, right = pads
    # 0：空 / 纯空白
    with pytest.raises(ContentValidationError) as e0:
        fn(left + right)
    assert e0.value.reason == "empty" and e0.value.length == 0
    # 1 与 max 被接受
    assert fn(left + ch + right) == ch
    assert fn(left + ch * max_len + right) == ch * max_len
    # max+1 被拒绝
    with pytest.raises(ContentValidationError) as e1:
        fn(left + ch * (max_len + 1) + right)
    assert e1.value.reason == "too_long"
    assert e1.value.length == max_len + 1
    assert e1.value.max_length == max_len
    assert e1.value.field == field


# Feature: knowledge-agent-app, Property 4: 消息与标题长度边界
@settings(max_examples=100, deadline=None)
@given(
    field=st.sampled_from(sorted(FIELDS)),
    value=st.one_of(
        st.none(),
        st.integers(),
        st.floats(),
        st.booleans(),
        st.binary(max_size=20),
        st.lists(st.text(max_size=5), max_size=3),
        st.tuples(st.text(max_size=5)),
        st.dictionaries(st.text(max_size=3), st.integers(), max_size=2),
    ),
)
def test_non_str_raises_type_error(field: str, value: object) -> None:
    fn, _max = FIELDS[field]
    with pytest.raises(TypeError):
        fn(value)  # type: ignore[arg-type]
