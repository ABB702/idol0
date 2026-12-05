"""API Key 掩码与文本脱敏（需求 2.12、20.1）。

掩码格式：8 个 ``*`` 加 Key 末 4 位；Key 长度不超过 4 时仅 8 个 ``*``。
本模块只依赖标准库，可被日志、执行轨迹、接口响应等任意位置复用。
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable

MASK_PREFIX = "********"

# ``Authorization: Bearer xxx`` 中的凭据。字符集包含 ``*``，使已掩码的文本再次脱敏时保持幂等。
_BEARER_RE = re.compile(r"\b(Bearer)([ \t]+)([A-Za-z0-9._~+/=*\-]+)", re.IGNORECASE)

_registry_lock = threading.Lock()
_known_api_keys: frozenset[str] = frozenset()


def mask_api_key(key: str) -> str:
    """返回 API Key 的掩码形式：8 个 ``*`` + 末 4 位（长度 ≤ 4 时仅 8 个 ``*``）。"""
    if len(key) <= 4:
        return MASK_PREFIX
    return MASK_PREFIX + key[-4:]


def set_known_api_keys(keys: Iterable[str]) -> None:
    """整体替换"已知 API Key"集合（保存设置后调用）；空串与纯空白会被忽略。"""
    cleaned = frozenset(k for k in keys if isinstance(k, str) and k.strip())
    global _known_api_keys
    with _registry_lock:
        _known_api_keys = cleaned


def get_known_api_keys() -> frozenset[str]:
    """返回当前登记的已知 API Key 集合（快照）。"""
    return _known_api_keys


def redact_text(text: str, known_keys: Iterable[str] | None = None) -> str:
    """把文本中的已知 API Key 明文与 ``Bearer ...`` 凭据替换为掩码。

    ``known_keys`` 为 None 时使用 :func:`set_known_api_keys` 登记的集合。
    较长的 Key 先替换，避免一个 Key 是另一个 Key 子串时残留明文。
    """
    if not text:
        return text
    keys = _known_api_keys if known_keys is None else known_keys
    # 去重并按长度降序；忽略空串与纯空白
    ordered = sorted({k for k in keys if isinstance(k, str) and k.strip()}, key=len, reverse=True)
    # 掩码保留了 Key 的末 4 位，它可能与相邻文本拼出新的 Key 明文（如 ``0000`` + ``0000``），
    # 因此重复替换直至不再含任何 Key。每轮替换至少让非 ``*`` 字符减少 4 个，必然终止。
    changed = True
    while changed:
        changed = False
        for key in ordered:
            if key in text:
                text = text.replace(key, mask_api_key(key))
                changed = True
    return _BEARER_RE.sub(_mask_bearer, text)


def _mask_bearer(m: re.Match[str]) -> str:
    token = m.group(3)
    # 已是掩码形式（8 个 ``*`` + 至多 4 位）的凭据保持不变，否则再次脱敏会把
    # ``********`` 变成 ``************``，破坏幂等性。
    if token.startswith(MASK_PREFIX) and len(token) <= len(MASK_PREFIX) + 4:
        return m.group(0)
    return f"{m.group(1)}{m.group(2)}{mask_api_key(token)}"
