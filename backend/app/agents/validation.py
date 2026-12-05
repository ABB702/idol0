"""聊天消息与会话标题校验（需求 3.5、3.10；设计 Property 4）。

契约（与 design.md Property 4 一致）：

- 聊天消息：去除首尾空白后，长度在 1 至 8000 个字符之间才被接受。
- 会话标题：去除首尾空白后，长度在 1 至 50 个字符之间才被接受。
- 长度按 Unicode 码点计（Python ``len(str)``），不是 UTF-16 码元或字节数；
  因此一个 emoji（单个码点）计 1。
- "空白" 指 Python ``str.strip()`` 认定的 Unicode 空白（含全角空格 U+3000、NBSP U+00A0 等）。
- 校验通过时返回去首尾空白后的规范化文本，调用方应存储该返回值，而不是原始输入。
- 校验失败抛出 :class:`ContentValidationError`，``reason`` 为 ``"empty"`` 或 ``"too_long"``，
  供 API 层映射为错误码、前端映射为"消息为空 / 超出长度上限"提示。
  校验不修改调用方持有的原始输入，"被拒绝时输入内容不丢失" 由调用方保留原值实现。

本模块是纯函数，不依赖数据库或网络。
"""

from __future__ import annotations

from typing import Final, Literal

MESSAGE_MIN_LENGTH: Final = 1
MESSAGE_MAX_LENGTH: Final = 8000
TITLE_MIN_LENGTH: Final = 1
TITLE_MAX_LENGTH: Final = 50

ValidationReason = Literal["empty", "too_long"]
ValidationField = Literal["message", "title"]

_FIELD_LABELS: Final[dict[str, str]] = {"message": "消息", "title": "会话标题"}


class ContentValidationError(ValueError):
    """消息或标题校验失败。

    属性：
        reason: 原因类别，``"empty"``（去空白后为空）或 ``"too_long"``（超过上限）。
        field: 被校验的字段，``"message"`` 或 ``"title"``。
        length: 去首尾空白后的长度（码点数）。
        max_length: 该字段允许的最大长度。
    """

    def __init__(
        self,
        reason: ValidationReason,
        field: ValidationField,
        length: int,
        max_length: int,
    ) -> None:
        self.reason: ValidationReason = reason
        self.field: ValidationField = field
        self.length = length
        self.max_length = max_length
        label = _FIELD_LABELS[field]
        if reason == "empty":
            text = f"{label}不能为空"
        else:
            text = f"{label}长度超过上限 {max_length} 个字符（当前 {length} 个）"
        super().__init__(text)


def _validate(
    value: str,
    *,
    field: ValidationField,
    min_length: int,
    max_length: int,
) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} 必须是 str，收到 {type(value).__name__}")
    normalized = value.strip()
    length = len(normalized)
    if length < min_length:
        raise ContentValidationError("empty", field, length, max_length)
    if length > max_length:
        raise ContentValidationError("too_long", field, length, max_length)
    return normalized


def validate_message(content: str) -> str:
    """校验聊天消息，返回去首尾空白后的文本；不合法时抛出 ``ContentValidationError``。"""
    return _validate(
        content,
        field="message",
        min_length=MESSAGE_MIN_LENGTH,
        max_length=MESSAGE_MAX_LENGTH,
    )


def validate_title(title: str) -> str:
    """校验会话标题，返回去首尾空白后的文本；不合法时抛出 ``ContentValidationError``。"""
    return _validate(
        title,
        field="title",
        min_length=TITLE_MIN_LENGTH,
        max_length=TITLE_MAX_LENGTH,
    )
