"""SimHash 近似去重（需求 22.9、22.10）。

算法（见 design.md 5.3 "判重"）：

1. 文本先做空白折叠：任意连续空白字符（``str.isspace``）合并为一个空格，并去除首尾空白。
2. 特征为折叠后文本的字符 3-gram（按 Unicode 码点滑窗）；折叠后长度不足 3 个字符时，
   特征取整个折叠后文本（仅一个特征）。
3. 特征权重为其在文本中的出现次数。
4. 每个特征取 ``blake2b(特征.encode("utf-8"), digest_size=8)`` 作为 64 位哈希（大端解释为无符号整数）。
5. 按位加权投票：某位为 1 则该位票数 +权重，为 0 则 -权重；最终票数 > 0 的位置 1，
   否则（含票数恰为 0 的平局）置 0。第 i 位对应哈希的 ``(h >> i) & 1``。

相似度定义为 ``sim = 1 - d / 64``（``d`` 为两个指纹的汉明距离），取值 0.00–1.00。
阈值 ``t`` 为不超过两位小数的 0.50–1.00，换算为整数 ``T = round(t * 100)``，判重条件
``sim >= t`` 等价于 ``d <= (100 - T) * 64 // 100``，全程整数运算，无浮点误差。
默认 ``t = 0.90`` 对应最大汉明距离 6；``t = 1.00`` 对应 0。

约定：

* 空文本（折叠后为空，含纯空白文本）的指纹为 0（全 0 指纹）。因此所有空文本彼此距离为 0。
* 指纹在 Python 内以无符号 64 位整数（``0 <= fp < 2**64``）表示。PostgreSQL 的 ``bigint`` 是有符号
  64 位，需用 :func:`to_signed64` / :func:`from_signed64` 转换；两者互为逆运算，且保持按位异或与
  popcount 不变，因此库内 ``bit_count(simhash # $1)`` 对有符号值同样给出正确的汉明距离
  （PostgreSQL 的 ``bit_count(bigint)`` 统计 64 位补码中 1 的个数）。
  若列类型为 ``bit(64)``（design.md 数据模型），可用 :func:`to_bit_string` / :func:`from_bit_string`。
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction

__all__ = [
    "FINGERPRINT_BITS",
    "DEFAULT_THRESHOLD",
    "MIN_THRESHOLD",
    "MAX_THRESHOLD",
    "fold_whitespace",
    "compute_simhash",
    "hamming_distance",
    "similarity",
    "similarity_exact",
    "threshold_percent",
    "max_distance",
    "is_duplicate",
    "to_signed64",
    "from_signed64",
    "to_bit_string",
    "from_bit_string",
]

FINGERPRINT_BITS = 64
_MASK64 = (1 << FINGERPRINT_BITS) - 1
_SIGN_BIT = 1 << (FINGERPRINT_BITS - 1)

DEFAULT_THRESHOLD = Decimal("0.90")
MIN_THRESHOLD = Decimal("0.50")
MAX_THRESHOLD = Decimal("1.00")

_WS_RE = re.compile(r"\s+")


def fold_whitespace(text: str) -> str:
    """把任意连续空白折叠为一个空格并去除首尾空白。"""
    return _WS_RE.sub(" ", text).strip()


def _features(folded: str) -> Counter[str]:
    """折叠后文本的字符 3-gram 及出现次数；长度不足 3 时取整个文本；空文本无特征。"""
    if not folded:
        return Counter()
    if len(folded) < 3:
        return Counter([folded])
    return Counter(folded[i : i + 3] for i in range(len(folded) - 2))


def _hash64(feature: str) -> int:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def compute_simhash(text: str) -> int:
    """计算文本的 64 位 SimHash 指纹（无符号整数，0 <= 返回值 < 2**64）。

    空文本（折叠空白后为空）返回 0（全 0 指纹）；票数平局的位取 0。
    """
    features = _features(fold_whitespace(text))
    if not features:
        return 0
    votes = [0] * FINGERPRINT_BITS
    for feature, weight in features.items():
        h = _hash64(feature)
        for bit in range(FINGERPRINT_BITS):
            if (h >> bit) & 1:
                votes[bit] += weight
            else:
                votes[bit] -= weight
    fingerprint = 0
    for bit, vote in enumerate(votes):
        if vote > 0:
            fingerprint |= 1 << bit
    return fingerprint


def _check_unsigned64(value: int, name: str = "指纹") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name}必须是整数")
    if not 0 <= value <= _MASK64:
        raise ValueError(f"{name}必须在 0 到 2**64-1 之间（无符号 64 位）")
    return value


def hamming_distance(fp_a: int, fp_b: int) -> int:
    """两个无符号 64 位指纹的汉明距离。"""
    return (_check_unsigned64(fp_a) ^ _check_unsigned64(fp_b)).bit_count()


def similarity_exact(fp_a: int, fp_b: int) -> Fraction:
    """精确相似度 ``1 - d/64``（有理数）。"""
    return 1 - Fraction(hamming_distance(fp_a, fp_b), FINGERPRINT_BITS)


def similarity(fp_a: int, fp_b: int) -> float:
    """相似度 ``1 - d/64``（浮点，仅用于展示；判重请用 :func:`is_duplicate`）。"""
    return float(similarity_exact(fp_a, fp_b))


def threshold_percent(threshold: Decimal | str | float | int) -> int:
    """把阈值 ``t`` 换算为整数百分比 ``T = round(t * 100)``。

    ``t`` 必须是不超过两位小数的 0.50–1.00，否则抛 ``ValueError``。浮点输入按其最短十进制表示
    解析（``0.9`` → ``Decimal("0.9")`` → ``T = 90``），不引入二进制浮点误差。
    """
    if isinstance(threshold, bool):
        raise ValueError("阈值不能是布尔值")
    try:
        if isinstance(threshold, Decimal):
            value = threshold
        elif isinstance(threshold, (str, int, float)):
            value = Decimal(str(threshold))
        else:
            raise TypeError("阈值类型必须是 Decimal、str、float 或 int")
    except InvalidOperation as exc:
        raise ValueError(f"无法解析阈值：{threshold!r}") from exc
    if not value.is_finite():
        raise ValueError(f"阈值必须是有限数：{threshold!r}")
    scaled = value * 100
    if scaled != scaled.to_integral_value():
        raise ValueError(f"阈值最多保留两位小数：{threshold!r}")
    if not MIN_THRESHOLD <= value <= MAX_THRESHOLD:
        raise ValueError(f"阈值必须在 0.50 到 1.00 之间：{threshold!r}")
    return int(scaled)


def max_distance(threshold: Decimal | str | float | int = DEFAULT_THRESHOLD) -> int:
    """阈值对应的最大汉明距离 ``⌊(100 - T) * 64 / 100⌋``，``T = round(t * 100)``。"""
    percent = threshold_percent(threshold)
    return (100 - percent) * FINGERPRINT_BITS // 100


def is_duplicate(
    fp_a: int,
    fp_b: int,
    threshold: Decimal | str | float | int = DEFAULT_THRESHOLD,
) -> bool:
    """判定两个指纹是否重复：``hamming_distance <= max_distance(threshold)``。"""
    return hamming_distance(fp_a, fp_b) <= max_distance(threshold)


def to_signed64(fingerprint: int) -> int:
    """无符号 64 位 → 有符号 64 位（PostgreSQL ``bigint`` 的补码解释）。"""
    value = _check_unsigned64(fingerprint)
    return value - (1 << FINGERPRINT_BITS) if value & _SIGN_BIT else value


def from_signed64(value: int) -> int:
    """有符号 64 位（PostgreSQL ``bigint``）→ 无符号 64 位。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("值必须是整数")
    if not -_SIGN_BIT <= value < _SIGN_BIT:
        raise ValueError("值必须在有符号 64 位范围内")
    return value & _MASK64


def to_bit_string(fingerprint: int) -> str:
    """无符号 64 位 → 64 个字符的 0/1 串（可转 PostgreSQL ``bit(64)``）。"""
    return format(_check_unsigned64(fingerprint), "064b")


def from_bit_string(bits: str) -> int:
    """64 个字符的 0/1 串（PostgreSQL ``bit(64)`` 的文本形式）→ 无符号 64 位。"""
    if len(bits) != FINGERPRINT_BITS or set(bits) - {"0", "1"}:
        raise ValueError("必须是 64 个字符的 0/1 串")
    return int(bits, 2)
