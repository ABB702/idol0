"""属性 27：SimHash 阈值换算与重复判定。

**Validates: Requirements 22.9, 22.10**
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.content.simhash import (
    compute_simhash,
    from_bit_string,
    from_signed64,
    hamming_distance,
    is_duplicate,
    max_distance,
    similarity,
    to_bit_string,
    to_signed64,
)

MASK64 = (1 << 64) - 1

fingerprints = st.integers(min_value=0, max_value=MASK64)
# 合法阈值：以整数百分比 50..100 生成，再换算为两位小数
percents = st.integers(min_value=50, max_value=100)
texts = st.text(max_size=200)


def _thr(percent: int) -> Decimal:
    return Decimal(percent) / Decimal(100)


def _oracle_distance(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


@settings(max_examples=200, deadline=None)
@given(a=fingerprints, b=fingerprints, p=percents)
def test_duplicate_iff_similarity_at_least_threshold(a: int, b: int, p: int) -> None:
    # Feature: knowledge-agent-app, Property 27: SimHash 阈值换算与重复判定
    d = _oracle_distance(a, b)
    expected_sim = 1 - Fraction(d, 64)
    t = Fraction(p, 100)
    expected = expected_sim >= t
    # 三种等价形式：有理数比较、整数距离上限、被测函数
    assert expected == (d <= (100 - p) * 64 // 100)
    assert is_duplicate(a, b, _thr(p)) is expected
    # 字符串与浮点形式的阈值结果一致
    assert is_duplicate(a, b, f"{p / 100:.2f}") is expected
    assert is_duplicate(a, b, p / 100) is expected


@settings(max_examples=100, deadline=None)
@given(p=percents)
def test_max_distance_formula(p: int) -> None:
    # Feature: knowledge-agent-app, Property 27: SimHash 阈值换算与重复判定
    assert max_distance(_thr(p)) == (100 - p) * 64 // 100
    assert 0 <= max_distance(_thr(p)) <= 32


@settings(max_examples=100, deadline=None)
@given(p1=percents, p2=percents)
def test_max_distance_monotonic(p1: int, p2: int) -> None:
    # Feature: knowledge-agent-app, Property 27: SimHash 阈值换算与重复判定
    if p1 <= p2:
        assert max_distance(_thr(p1)) >= max_distance(_thr(p2))
    else:
        assert max_distance(_thr(p1)) <= max_distance(_thr(p2))


# Feature: knowledge-agent-app, Property 27: SimHash 阈值换算与重复判定
def test_max_distance_anchor_values() -> None:
    assert max_distance("0.90") == 6
    assert max_distance(0.9) == 6
    assert max_distance(Decimal("1.00")) == 0
    assert max_distance(1) == 0
    assert max_distance("0.50") == 32
    assert max_distance(0.5) == 32
    assert max_distance() == 6  # 默认阈值


@settings(max_examples=100, deadline=None)
@given(text=texts, p=percents)
def test_same_text_same_fingerprint_and_duplicate(text: str, p: int) -> None:
    # Feature: knowledge-agent-app, Property 27: SimHash 阈值换算与重复判定
    fp1 = compute_simhash(text)
    fp2 = compute_simhash(str(text))
    assert 0 <= fp1 <= MASK64
    assert fp1 == fp2
    assert similarity(fp1, fp2) == 1.0
    assert is_duplicate(fp1, fp2, _thr(p))


@settings(max_examples=100, deadline=None)
@given(a=fingerprints, b=fingerprints)
def test_similarity_symmetric_and_in_range(a: int, b: int) -> None:
    # Feature: knowledge-agent-app, Property 27: SimHash 阈值换算与重复判定
    s = similarity(a, b)
    assert s == similarity(b, a)
    assert 0.0 <= s <= 1.0
    assert s == float(1 - Fraction(_oracle_distance(a, b), 64))
    assert similarity(a, a) == 1.0
    assert hamming_distance(a, b) == hamming_distance(b, a)


@settings(max_examples=100, deadline=None)
@given(a=fingerprints, b=fingerprints, c=fingerprints, p=percents)
def test_hamming_triangle_inequality(a: int, b: int, c: int, p: int) -> None:
    # Feature: knowledge-agent-app, Property 27: SimHash 阈值换算与重复判定
    assert hamming_distance(a, c) <= hamming_distance(a, b) + hamming_distance(b, c)
    assert hamming_distance(a, b) == 0 or a != b
    assert (hamming_distance(a, b) == 0) == (a == b)
    # 对称性同样适用于判重
    assert is_duplicate(a, b, _thr(p)) == is_duplicate(b, a, _thr(p))


_ws_chars = st.sampled_from([" ", "\t", "\n", "\r", "\u3000", "\u00a0", "\x0b", "\x0c"])
_ws_runs = st.lists(_ws_chars, min_size=1, max_size=5).map("".join)
_words = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters=" \t\n\r\x0b\x0c\u3000\u00a0"),
    min_size=1,
    max_size=10,
).filter(lambda s: not any(ch.isspace() for ch in s))


@settings(max_examples=100, deadline=None)
@given(
    words=st.lists(_words, min_size=0, max_size=8),
    seps=st.lists(_ws_runs, min_size=9, max_size=9),
    lead=_ws_runs,
    trail=_ws_runs,
)
def test_whitespace_folding_preserves_fingerprint(
    words: list[str], seps: list[str], lead: str, trail: str
) -> None:
    # Feature: knowledge-agent-app, Property 27: SimHash 阈值换算与重复判定
    canonical = " ".join(words)
    noisy = lead + "".join(w + seps[i] for i, w in enumerate(words[:-1])) + (words[-1] if words else "") + trail
    assert compute_simhash(noisy) == compute_simhash(canonical)


@settings(max_examples=100, deadline=None)
@given(a=fingerprints, b=fingerprints)
def test_signed_unsigned_roundtrip_preserves_xor_and_popcount(a: int, b: int) -> None:
    # Feature: knowledge-agent-app, Property 27: SimHash 阈值换算与重复判定
    sa, sb = to_signed64(a), to_signed64(b)
    assert -(1 << 63) <= sa < (1 << 63)
    assert from_signed64(sa) == a
    assert to_signed64(from_signed64(sa)) == sa
    # 有符号值异或后按 64 位补码统计 popcount，与无符号一致
    assert ((sa ^ sb) & MASK64).bit_count() == _oracle_distance(a, b)
    assert from_signed64(sa ^ sb) == a ^ b
    assert bin(sa & MASK64).count("1") == bin(a).count("1")
    # bit(64) 文本形式同样互逆
    assert from_bit_string(to_bit_string(a)) == a


@settings(max_examples=100, deadline=None)
@given(
    bad=st.one_of(
        st.integers(min_value=-1000, max_value=49).map(lambda n: Decimal(n) / 100),
        st.integers(min_value=101, max_value=100000).map(lambda n: Decimal(n) / 100),
        # 超过两位小数（且在 0.50–1.00 内）
        st.integers(min_value=5000, max_value=9999).map(lambda n: Decimal(n) / 10000).filter(
            lambda d: d * 100 != (d * 100).to_integral_value()
        ),
    )
)
def test_invalid_threshold_raises_value_error(bad: Decimal) -> None:
    # Feature: knowledge-agent-app, Property 27: SimHash 阈值换算与重复判定
    for candidate in (bad, str(bad)):
        with pytest.raises(ValueError):
            max_distance(candidate)
        with pytest.raises(ValueError):
            is_duplicate(0, 0, candidate)


# Feature: knowledge-agent-app, Property 27: SimHash 阈值换算与重复判定
@pytest.mark.parametrize(
    "bad",
    [
        0.49, 1.01, 0.0, -0.9, 2, 0, 0.905, 0.999, "0.505", "abc", "",
        float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("Infinity"),
        True, False,
    ],
)
def test_invalid_threshold_edge_cases(bad: object) -> None:
    with pytest.raises(ValueError):
        max_distance(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        is_duplicate(1, 2, bad)  # type: ignore[arg-type]
