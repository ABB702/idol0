"""外部模型调用的错误分类与映射（需求 3.8、20.3–20.6、2.8）。

错误类别与对外展示类别一致：鉴权失败、余额不足、超时、限流、网络错误，另有请求参数错误
与其他错误。``retryable`` 仅对限流与超时类为 True（需求 20.4）。

本模块不直接依赖 httpx：``openai`` SDK 已把 HTTP 层的超时与连接错误包装为
``APITimeoutError`` / ``APIConnectionError``。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from enum import StrEnum
from typing import Any

import openai

from app.redact import get_known_api_keys, redact_text


class LLMErrorKind(StrEnum):
    """错误类别；取值同时用作接口里的错误类型字符串。"""

    AUTH = "auth"
    INSUFFICIENT_BALANCE = "insufficient_balance"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    NETWORK = "network"
    BAD_REQUEST = "bad_request"
    OTHER = "other"


# 对外展示类别（需求 3.8：鉴权失败、余额不足、超时、限流、网络错误）
DISPLAY_LABELS: dict[LLMErrorKind, str] = {
    LLMErrorKind.AUTH: "鉴权失败",
    LLMErrorKind.INSUFFICIENT_BALANCE: "余额不足",
    LLMErrorKind.TIMEOUT: "超时",
    LLMErrorKind.RATE_LIMIT: "限流",
    LLMErrorKind.NETWORK: "网络错误",
    LLMErrorKind.BAD_REQUEST: "请求参数错误",
    LLMErrorKind.OTHER: "其他错误",
}

# 仅限流与超时类可重试（需求 20.4）
RETRYABLE_KINDS: frozenset[LLMErrorKind] = frozenset({LLMErrorKind.RATE_LIMIT, LLMErrorKind.TIMEOUT})


def kind_from_status(status_code: int) -> LLMErrorKind:
    """HTTP 状态码 → 错误类别：401/403 → auth，402 → insufficient_balance，429 → rate_limit，
    400/422 → bad_request，其余 → other。"""
    if status_code in (401, 403):
        return LLMErrorKind.AUTH
    if status_code == 402:
        return LLMErrorKind.INSUFFICIENT_BALANCE
    if status_code == 429:
        return LLMErrorKind.RATE_LIMIT
    if status_code in (400, 422):
        return LLMErrorKind.BAD_REQUEST
    return LLMErrorKind.OTHER


class LLMError(Exception):
    """外部模型调用失败。携带错误类型与原因，供调用方按各自的降级规则处理。"""

    def __init__(
        self,
        kind: LLMErrorKind,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = LLMErrorKind(kind)
        self.message = message
        self.status_code = status_code
        self.code = code  # 模型服务返回的错误码（若有）
        self.attempts = 1  # 本次调用实际发起的尝试次数（由 call_with_retry 写入）

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE_KINDS

    @property
    def display_category(self) -> str:
        """对外展示的错误类别（中文）。"""
        return DISPLAY_LABELS[self.kind]

    @property
    def error_code(self) -> str | None:
        """日志用错误码：优先服务返回的错误码，其次 HTTP 状态码。"""
        if self.code:
            return self.code
        return str(self.status_code) if self.status_code is not None else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "category": self.display_category,
            "message": self.message,
            "status_code": self.status_code,
            "code": self.code,
            "retryable": self.retryable,
        }

    def __str__(self) -> str:
        return f"[{self.kind.value}] {self.message}"


def _redact(text: str, known_keys: Iterable[str] | None) -> str:
    keys = set(get_known_api_keys())
    if known_keys:
        keys.update(k for k in known_keys if k)
    return redact_text(text, keys)


def _server_message(exc: openai.APIStatusError) -> str:
    """优先取服务返回的 ``error.message``；否则退回响应文本 / SDK 消息。"""
    body = exc.body
    if isinstance(body, dict):
        msg = body.get("message")
        if isinstance(msg, str) and msg.strip():
            return msg.strip()
    elif isinstance(body, str) and body.strip():
        return body.strip()[:500]
    return str(exc.message or f"HTTP {exc.status_code}")


def to_llm_error(exc: BaseException, known_keys: Iterable[str] | None = None) -> LLMError:
    """把调用中抛出的异常映射为 :class:`LLMError`；已是 LLMError 的原样返回。

    错误信息会按 ``known_keys`` 与全局已登记的 API Key 脱敏（服务端可能在报错里回显 Key）。
    """
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, openai.APIStatusError):
        message = _redact(_server_message(exc), known_keys)
        code = getattr(exc, "code", None)
        return LLMError(
            kind_from_status(exc.status_code),
            message,
            status_code=exc.status_code,
            code=_redact(str(code), known_keys) if code else None,
        )
    # APITimeoutError 是 APIConnectionError 的子类，必须先判断
    if isinstance(exc, openai.APITimeoutError):
        return LLMError(LLMErrorKind.TIMEOUT, "请求超时")
    if isinstance(exc, openai.APIConnectionError):
        detail = _redact(str(exc.__cause__ or exc.message or ""), known_keys)
        return LLMError(LLMErrorKind.NETWORK, f"连接失败：{detail}" if detail else "连接失败")
    if isinstance(exc, TimeoutError):  # asyncio.TimeoutError 在 3.11+ 即 TimeoutError
        return LLMError(LLMErrorKind.TIMEOUT, "请求超时")
    # 流式读取中途抛出的 httpx 异常不会被 SDK 包装；按类名识别，避免直接依赖 openai 内部使用的 httpx 版本
    base_names = {c.__name__ for c in type(exc).__mro__ if c.__module__.startswith("httpx")}
    if "TimeoutException" in base_names:
        return LLMError(LLMErrorKind.TIMEOUT, "请求超时")
    if "TransportError" in base_names or isinstance(exc, ConnectionError):
        detail = _redact(str(exc) or exc.__class__.__name__, known_keys)
        return LLMError(LLMErrorKind.NETWORK, f"连接失败：{detail}")
    detail = _redact(str(exc) or exc.__class__.__name__, known_keys)
    return LLMError(LLMErrorKind.OTHER, detail)


# --------------------------------------------------------------------------- 测试连接分类（需求 2.8）


class ConnectionTestCategory(StrEnum):
    """测试连接失败原因：鉴权失败、服务地址不可达、模型名称不存在、请求超时、其他错误。"""

    AUTH = "auth_failed"
    UNREACHABLE = "unreachable"
    MODEL_NOT_FOUND = "model_not_found"
    TIMEOUT = "timeout"
    OTHER = "other"


CONNECTION_TEST_LABELS: dict[ConnectionTestCategory, str] = {
    ConnectionTestCategory.AUTH: "鉴权失败",
    ConnectionTestCategory.UNREACHABLE: "服务地址不可达",
    ConnectionTestCategory.MODEL_NOT_FOUND: "模型名称不存在",
    ConnectionTestCategory.TIMEOUT: "请求超时",
    ConnectionTestCategory.OTHER: "其他错误",
}

_MODEL_MISSING_RE = re.compile(
    r"model.{0,40}(not\s+exist|does\s+not\s+exist|not\s+found|not\s+supported|invalid|unknown)"
    r"|(not\s+exist|not\s+found|invalid|unknown).{0,20}model|模型.{0,10}(不存在|无效)",
    re.IGNORECASE,
)


def _is_model_missing(err: LLMError) -> bool:
    if err.code and err.code.lower() in ("model_not_found", "model_not_exist"):
        return True
    if err.status_code in (400, 404, 422):
        return bool(_MODEL_MISSING_RE.search(err.message))
    return False


def classify_connection_failure(err: LLMError) -> ConnectionTestCategory:
    """把测试请求的失败归入需求 2.8 的类别。"""
    if err.kind is LLMErrorKind.AUTH:
        return ConnectionTestCategory.AUTH
    if err.kind is LLMErrorKind.NETWORK:
        return ConnectionTestCategory.UNREACHABLE
    if err.kind is LLMErrorKind.TIMEOUT:
        return ConnectionTestCategory.TIMEOUT
    if _is_model_missing(err):
        return ConnectionTestCategory.MODEL_NOT_FOUND
    return ConnectionTestCategory.OTHER
