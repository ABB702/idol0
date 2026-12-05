"""Router_Agent：问题复杂度路由（需求 4.1、4.2、4.3、4.5、4.6；设计 Property 6）。

- :func:`resolve_route` 是纯函数：把 Router 的原始结果（合法取值 / 非法值 / 异常）与"强制检索"开关
  解析为 :class:`RouteDecision`，字段与 ``ChatState`` 的 ``route``、``route_source``、``route_failure`` 一致。
- :func:`route_message` 负责调用 LLM（非流式、``temperature=0``、10 秒整体超时），再交给 ``resolve_route``。
  强制检索时不调用 LLM；任何失败、超时、非法输出均退化为 complex / fallback，不向调用方抛出业务异常。
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Optional, Protocol

from app.agents.history import DEFAULT_MAX_TURNS, Turn
from app.agents.prompts import get_router_prompt
from app.llm.errors import LLMError, LLMErrorKind

Route = Literal["simple", "complex"]
RouteSource = Literal["router", "forced", "fallback"]
RouteFailure = Literal["failed", "timeout", "invalid"]

ROUTER_TIMEOUT = 10.0  # 路由整体超时（需求 4.6）
ROUTER_MAX_TOKENS = 32  # 只需输出 {"route": "..."}

_VALID_ROUTES: frozenset[str] = frozenset({"simple", "complex"})


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """路由结果；字段同 ``ChatState`` 的 route / route_source / route_failure。"""

    route: Route
    route_source: RouteSource
    route_failure: Optional[RouteFailure] = None


class RouterLLM(Protocol):
    """Router 所需的 LLM 能力；``app.llm.client.LLMClient`` 满足该协议。"""

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        timeout: float,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        call_type: str = "complete",
        retry: bool = True,
    ) -> str: ...


def _fallback(failure: RouteFailure) -> RouteDecision:
    return RouteDecision("complex", "fallback", failure)


def resolve_route(result: object, force: bool = False) -> RouteDecision:
    """把 Router 原始结果解析为路由决定（纯函数）。

    - ``force`` 为真：恒为 complex / forced，忽略 ``result``。
    - ``result`` 为 ``"simple"`` / ``"complex"``：对应路由，来源 router。
    - ``result`` 为异常实例：超时（``TimeoutError`` 或 timeout 类 ``LLMError``）记 timeout，其余记 failed；
      均走 complex / fallback。
    - 其他任何值（含 ``None``、大小写不符、其他字符串）记 invalid，走 complex / fallback。
    """
    if force:
        return RouteDecision("complex", "forced", None)
    if isinstance(result, BaseException):
        if isinstance(result, TimeoutError) or (
            isinstance(result, LLMError) and result.kind == LLMErrorKind.TIMEOUT
        ):
            return _fallback("timeout")
        return _fallback("failed")
    if isinstance(result, str) and result in _VALID_ROUTES:
        return RouteDecision(result, "router", None)  # type: ignore[arg-type]
    return _fallback("invalid")


_FENCE_RE = re.compile(r"^```[A-Za-z0-9_-]*\s*(.*?)\s*```$", re.DOTALL)


def parse_router_output(text: object) -> Optional[str]:
    """从模型输出提取 route 取值；容忍代码块包裹、大小写、首尾空白与多余字段。

    返回 ``"simple"`` / ``"complex"``；无法解析或取值非法时返回原始值的字符串形式或 ``None``，
    交由 :func:`resolve_route` 判为 invalid。
    """
    if not isinstance(text, str):
        return None
    body = text.strip()
    m = _FENCE_RE.match(body)
    if m:
        body = m.group(1).strip()
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("route")
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if normalized in _VALID_ROUTES else value


def build_router_messages(message: str, history: Sequence[Turn]) -> list[dict[str, Any]]:
    """系统提示词 + 最近 10 轮历史 + 用户最新问题。"""
    messages: list[dict[str, Any]] = [{"role": "system", "content": get_router_prompt()}]
    for turn in list(history)[-DEFAULT_MAX_TURNS:]:
        messages.append({"role": "user", "content": turn.user})
        messages.append({"role": "assistant", "content": turn.assistant})
    messages.append({"role": "user", "content": message})
    return messages


async def route_message(
    llm: RouterLLM,
    message: str,
    history: Sequence[Turn],
    *,
    force: bool = False,
    timeout: float = ROUTER_TIMEOUT,
) -> RouteDecision:
    """判定问题走简单还是复杂路径。

    ``force`` 为真时不调用 LLM。否则以 ``temperature=0``、非流式、JSON 模式调用，整体时限 ``timeout``
    （默认 10 秒，含网络与排队；关闭 LLM 客户端内部重试）。失败 / 超时 / 非法输出一律返回
    complex / fallback 及失败类别；任务被取消时照常向上传播。
    """
    if force:
        return resolve_route(None, True)
    try:
        raw = await asyncio.wait_for(
            llm.complete(
                build_router_messages(message, history),
                timeout=timeout,
                json_mode=True,
                temperature=0,
                max_tokens=ROUTER_MAX_TOKENS,
                call_type="router",
                retry=False,
            ),
            timeout,
        )
    except TimeoutError as exc:
        return resolve_route(exc, False)
    except Exception as exc:  # LLMError 及其他调用异常；CancelledError 不在此列
        return resolve_route(exc, False)
    return resolve_route(parse_router_output(raw), False)
