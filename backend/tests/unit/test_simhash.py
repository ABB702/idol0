"""SimHash 单元测试（任务 5.14，需求 22.9、22.10）。"""

from __future__ import annotations

from decimal import Decimal

import pytest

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

TEXT = "SimHash 是一种局部敏感哈希算法，常用于海量文本的近似去重。" * 5


def test_empty_and_whitespace_text_gives_zero_fingerprint():
    assert compute_simhash("") == 0
    assert compute_simhash(" \n\t\u3000 ") == 0


def test_short_text_uses_whole_text_as_single_feature():
    # 单一特征：指纹等于该特征哈希（每位票数 ±1）
    from app.content.simhash import _hash64

    assert compute_simhash("ab") == _hash64("ab")
    assert compute_simhash("a") == _hash64("a")


def test_deterministic_and_in_64_bit_range():
    fp = compute_simhash(TEXT)
    assert fp == compute_simhash(TEXT)
    assert 0 <= fp < 2**64


def test_whitespace_folding_does_not_change_fingerprint():
    assert compute_simhash("hello   world\n\nfoo") == compute_simhash(" hello world foo ")


def test_identical_text_similarity_one_and_duplicate_at_any_threshold():
    fp = compute_simhash(TEXT)
    assert similarity(fp, fp) == 1.0
    for t in ("0.50", "0.90", "1.00"):
        assert is_duplicate(fp, fp, t)


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [("0.90", 6), (0.9, 6), (Decimal("0.90"), 6), ("1.00", 0), (1, 0), ("0.50", 32), ("0.95", 3), ("0.75", 16)],
)
def test_max_distance(threshold, expected):
    assert max_distance(threshold) == expected


def test_default_threshold_is_090_with_max_distance_6():
    assert max_distance() == 6


@pytest.mark.parametrize("bad", ["0.49", "1.01", "0.905", 0.123, "abc", float("nan")])
def test_invalid_threshold_rejected(bad):
    with pytest.raises(ValueError):
        max_distance(bad)


def test_is_duplicate_boundary_at_default_threshold():
    assert is_duplicate(0, 0b111111)  # d = 6
    assert not is_duplicate(0, 0b1111111)  # d = 7
    assert hamming_distance(0, 2**64 - 1) == 64
    assert similarity(0, 2**64 - 1) == 0.0


def test_similarity_symmetric():
    a, b = compute_simhash(TEXT), compute_simhash(TEXT + "补充内容")
    assert similarity(a, b) == similarity(b, a)


def test_signed_unsigned_roundtrip_and_popcount_preserved():
    for fp in (0, 1, 2**63 - 1, 2**63, 2**64 - 1, compute_simhash(TEXT)):
        s = to_signed64(fp)
        assert -(2**63) <= s < 2**63
        assert from_signed64(s) == fp
    assert to_signed64(2**64 - 1) == -1
    assert to_signed64(2**63) == -(2**63)
    # bigint 异或后取 64 位补码的 popcount 与无符号汉明距离一致
    a, b = 2**64 - 1, 5
    assert (to_signed64(a) ^ to_signed64(b)) & (2**64 - 1) == a ^ b
    assert hamming_distance(a, b) == ((to_signed64(a) ^ to_signed64(b)) & (2**64 - 1)).bit_count()


def test_bit_string_roundtrip():
    fp = compute_simhash(TEXT)
    bits = to_bit_string(fp)
    assert len(bits) == 64
    assert from_bit_string(bits) == fp


def test_out_of_range_inputs_rejected():
    with pytest.raises(ValueError):
        hamming_distance(-1, 0)
    with pytest.raises(ValueError):
        to_signed64(2**64)
    with pytest.raises(ValueError):
        from_signed64(2**63)
