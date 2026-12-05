"""评测输出的解析与校验（需求 17.4–17.7、18.1、18.2、18.5、18.6）。

职责：
- ``parse_validate``：把评测模型的原始输出解析为 ``EvaluationResult``，失败时抛出
  带失败类别的 ``EvalParseError``；
- ``serialize``：把 ``EvaluationResult`` 序列化为恰好 12 个字段的 JSON 文本，
  分数为两位小数的 JSON 数值；
- ``apply_conflict_rule``：检索上下文为空时把 ``conflict_disclosure`` 记为 1.00。

分数内部以 ``Decimal`` 表示：解析时 JSON 浮点直接按十进制文本构造 ``Decimal``，
避免二进制浮点导致 0.855 之类的值舍入错误，也保证"序列化 → 再解析"逐字段相等。
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Any

# 评测提示词输出 schema 中的 6 个维度，顺序与原文一致
SCORE_FIELDS: tuple[str, ...] = (
    "correctness",
    "groundedness",
    "relevance",
    "completeness",
    "unsupported_claim",
    "conflict_disclosure",
)
REASON_SUFFIX = "_reason"
REASON_FIELDS: tuple[str, ...] = tuple(f"{name}{REASON_SUFFIX}" for name in SCORE_FIELDS)
# 序列化输出的字段顺序：每个分数紧跟其理由，与评测提示词 schema 一致
SCHEMA_FIELDS: tuple[str, ...] = tuple(
    key for name in SCORE_FIELDS for key in (name, f"{name}{REASON_SUFFIX}")
)

REASON_MIN_LEN = 1
REASON_MAX_LEN = 500

_TWO_PLACES = Decimal("0.01")
_ZERO = Decimal(0)
_ONE = Decimal(1)


class EvalFailureCategory(StrEnum):
    """评测失败类别（需求 18.4），取值作为持久化到 attempts 的 failure_category。"""

    INVALID_JSON = "invalid_json"  # 非合法 JSON（含不是单个 JSON 对象）
    MISSING_FIELD = "missing_field"  # 字段缺失
    FIELD_TYPE = "field_type"  # 字段类型错误
    SCORE_OUT_OF_RANGE = "score_out_of_range"  # 分数越界
    REASON_INVALID = "reason_invalid"  # 理由为空或超长
    TIMEOUT = "timeout"  # 请求超时（由调用方使用）


class EvalParseError(ValueError):
    """评测输出未通过校验。``category`` 为失败类别，``message`` 为说明。"""

    def __init__(self, category: EvalFailureCategory, message: str) -> None:
        super().__init__(f"{category.value}: {message}")
        self.category = category
        self.message = message


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """一次评测的结果：6 个维度分数（两位小数 Decimal）及各自的一句话理由。"""

    correctness: Decimal
    correctness_reason: str
    groundedness: Decimal
    groundedness_reason: str
    relevance: Decimal
    relevance_reason: str
    completeness: Decimal
    completeness_reason: str
    unsupported_claim: Decimal
    unsupported_claim_reason: str
    conflict_disclosure: Decimal
    conflict_disclosure_reason: str

    def to_dict(self) -> dict[str, Decimal | str]:
        """按 schema 顺序返回字段字典（分数为 Decimal）。"""
        return {f.name: getattr(self, f.name) for f in fields(self)}


# 去掉可选的单层 Markdown 代码块包裹：```json\n...\n``` 或 ```\n...\n```
_FENCE_RE = re.compile(r"\A```[^\n`]*\n(.*?)\n?[ \t]*```\Z", re.DOTALL)


def _unwrap(raw: str) -> str:
    text = raw.strip()
    m = _FENCE_RE.match(text)
    if m is not None:
        text = m.group(1).strip()
    return text


def _reject_constant(name: str) -> Any:
    # json 默认接受 NaN / Infinity / -Infinity，这里一律拒绝
    raise ValueError(f"不允许的 JSON 常量: {name}")


def _round2(value: Decimal) -> Decimal:
    q = value.quantize(_TWO_PLACES, rounding=ROUND_HALF_UP)
    return _ZERO.quantize(_TWO_PLACES) if q == 0 else q  # 归一化 -0.00


def _is_number(v: object) -> bool:
    # bool 是 int 的子类，必须显式排除
    return isinstance(v, (int, Decimal)) and not isinstance(v, bool)


def parse_validate(raw: str) -> EvaluationResult:
    """解析并校验评测模型的一次输出。

    校验顺序（同一输出多处不合法时按此顺序报告首个类别）：
    非合法 JSON → 字段缺失 → 字段类型错误 → 分数越界 → 理由为空或超长。
    成功时分数四舍五入（ROUND_HALF_UP）到两位小数；schema 之外的额外字段被忽略。

    Raises:
        EvalParseError: 校验失败，``category`` 为失败类别。
    """
    if not isinstance(raw, str):
        raise EvalParseError(EvalFailureCategory.INVALID_JSON, "输出不是字符串")
    text = _unwrap(raw)
    try:
        data = json.loads(text, parse_float=Decimal, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:  # JSONDecodeError 是 ValueError 子类
        raise EvalParseError(EvalFailureCategory.INVALID_JSON, f"无法解析为 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise EvalParseError(EvalFailureCategory.INVALID_JSON, "输出不是单个 JSON 对象")

    missing = [k for k in SCHEMA_FIELDS if k not in data]
    if missing:
        raise EvalParseError(EvalFailureCategory.MISSING_FIELD, f"缺少字段: {', '.join(missing)}")

    bad_type = [k for k in SCORE_FIELDS if not _is_number(data[k])] + [
        k for k in REASON_FIELDS if not isinstance(data[k], str)
    ]
    if bad_type:
        raise EvalParseError(EvalFailureCategory.FIELD_TYPE, f"字段类型错误: {', '.join(bad_type)}")

    scores = {k: Decimal(data[k]) for k in SCORE_FIELDS}
    out_of_range = [k for k, v in scores.items() if not (_ZERO <= v <= _ONE)]
    if out_of_range:
        raise EvalParseError(
            EvalFailureCategory.SCORE_OUT_OF_RANGE, f"分数不在 [0, 1] 内: {', '.join(out_of_range)}"
        )

    reasons = {k: data[k].strip() for k in REASON_FIELDS}
    bad_reason = [k for k, v in reasons.items() if not (REASON_MIN_LEN <= len(v) <= REASON_MAX_LEN)]
    if bad_reason:
        raise EvalParseError(
            EvalFailureCategory.REASON_INVALID,
            f"理由为空或超过 {REASON_MAX_LEN} 字符: {', '.join(bad_reason)}",
        )

    kwargs: dict[str, Decimal | str] = {}
    for name in SCORE_FIELDS:
        kwargs[name] = _round2(scores[name])
        kwargs[f"{name}{REASON_SUFFIX}"] = reasons[f"{name}{REASON_SUFFIX}"]
    return EvaluationResult(**kwargs)  # type: ignore[arg-type]


def serialize(result: EvaluationResult) -> str:
    """序列化为恰好 12 个字段的 JSON 对象文本。

    分数输出为两位小数的 JSON 数值（如 ``0.86``、``1.00``），理由为 JSON 字符串。
    """
    parts: list[str] = []
    for name in SCORE_FIELDS:
        score = _round2(Decimal(getattr(result, name)))
        parts.append(f'{json.dumps(name)}: {score:.2f}')
        reason = getattr(result, f"{name}{REASON_SUFFIX}")
        parts.append(f'{json.dumps(name + REASON_SUFFIX)}: {json.dumps(reason, ensure_ascii=False)}')
    return "{" + ", ".join(parts) + "}"


def _context_is_empty(retrieved_context: str | Sequence[str] | None) -> bool:
    if retrieved_context is None:
        return True
    if isinstance(retrieved_context, str):
        return not retrieved_context.strip()
    return all(not part.strip() for part in retrieved_context)


def apply_conflict_rule(
    result: EvaluationResult, retrieved_context: str | Sequence[str] | None
) -> EvaluationResult:
    """检索上下文为空（None、空白串或全为空白的片段列表）时，将 conflict_disclosure 记为 1.00。

    否则原样返回。不修改传入对象，返回新对象。
    """
    if _context_is_empty(retrieved_context):
        return replace(result, conflict_disclosure=Decimal("1.00"))
    return result
