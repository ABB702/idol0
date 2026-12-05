"""Router_Agent 单元测试：注入假 LLM，不发真实网络请求（需求 4.1、4.2、4.3、4.5、4.6）。"""

from __future__ import annotations

import asyncio

import pytest

from app.agents.history import Turn
from app.agents.router import (
    RouteDecision,
    parse_router_output,
    resolve_route,
    route_message,
)
from app.llm.errors import LLMError, LLMErrorKind


class FakeLLM:
    def __init__(self, reply: str | BaseException | None = None, delay: float = 0.0) -> None:
        self.reply = reply
        self.delay = delay
        self.calls: list[dict] = []

    async def complete(self, messages, **kwargs) -> str:
        self.calls.append({"messages": list(messages), **kwargs})
        if self.delay:
            await asyncio.sleep(self.delay)
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply or ""


# ---------------------------------------------------------------- resolve_route


@pytest.mark.parametrize("result", ["simple", "complex", "garbage", None, TimeoutError()])
def test_force_always_complex_forced(result):
    assert resolve_route(result, True) == RouteDecision("complex", "forced", None)


def test_simple_and_complex():
    assert resolve_route("simple", False) == RouteDecision("simple", "router", None)
    assert resolve_route("complex", False) == RouteDecision("complex", "router", None)


@pytest.mark.parametrize("result", ["Simple", "", "other", None, 1, {"route": "simple"}])
def test_invalid_values_fallback(result):
    assert resolve_route(result, False) == RouteDecision("complex", "fallback", "invalid")


def test_exceptions_fallback():
    assert resolve_route(RuntimeError("x"), False) == RouteDecision("complex", "fallback", "failed")
    assert resolve_route(LLMError(LLMErrorKind.NETWORK, "x"), False).route_failure == "failed"
    assert resolve_route(TimeoutError(), False) == RouteDecision("complex", "fallback", "timeout")
    assert resolve_route(LLMError(LLMErrorKind.TIMEOUT, "x"), False).route_failure == "timeout"


# ---------------------------------------------------------------- parse_router_output


@pytest.mark.parametrize(
    "text",
    [
        '{"route": "simple"}',
        '  {"route":"SIMPLE"}\n',
        '```json\n{"route": "Simple", "reason": "x"}\n```',
        '{"route": " simple ", "extra": 1}',
    ],
)
def test_parse_tolerant(text):
    assert parse_router_output(text) == "simple"


@pytest.mark.parametrize("text", ["not json", "[]", '{"route": 1}', '{"x": "simple"}', "", None])
def test_parse_unparseable(text):
    assert resolve_route(parse_router_output(text), False).route_failure == "invalid"


# ---------------------------------------------------------------- route_message


async def test_force_does_not_call_llm():
    llm = FakeLLM('{"route": "simple"}')
    assert await route_message(llm, "q", [], force=True) == RouteDecision("complex", "forced", None)
    assert llm.calls == []


async def test_simple_and_complex_calls_with_params():
    history = [Turn(f"u{i}", f"a{i}") for i in range(12)]
    llm = FakeLLM('{"route": "simple"}')
    assert await route_message(llm, "你好", history, force=False) == RouteDecision("simple", "router", None)
    call = llm.calls[0]
    assert call["temperature"] == 0 and call["json_mode"] is True and call["timeout"] == 10.0
    assert call["retry"] is False
    msgs = call["messages"]
    assert msgs[0]["role"] == "system"
    assert msgs[-1] == {"role": "user", "content": "你好"}
    assert len(msgs) == 1 + 10 * 2 + 1  # 最近 10 轮
    assert msgs[1]["content"] == "u2"

    llm2 = FakeLLM('```json\n{"route": "COMPLEX"}\n```')
    assert (await route_message(llm2, "q", [])).route == "complex"
    assert (await route_message(llm2, "q", [])).route_source == "router"


@pytest.mark.parametrize("reply", ["not json", '{"route": "maybe"}', "[]", ""])
async def test_invalid_output(reply):
    got = await route_message(FakeLLM(reply), "q", [])
    assert got == RouteDecision("complex", "fallback", "invalid")


async def test_llm_error():
    got = await route_message(FakeLLM(LLMError(LLMErrorKind.AUTH, "x")), "q", [])
    assert got == RouteDecision("complex", "fallback", "failed")


async def test_llm_timeout_error():
    got = await route_message(FakeLLM(LLMError(LLMErrorKind.TIMEOUT, "x")), "q", [])
    assert got == RouteDecision("complex", "fallback", "timeout")


async def test_overall_timeout():
    llm = FakeLLM('{"route": "simple"}', delay=5.0)
    got = await route_message(llm, "q", [], timeout=0.05)
    assert got == RouteDecision("complex", "fallback", "timeout")


async def test_cancellation_propagates():
    task = asyncio.create_task(route_message(FakeLLM('{"route": "simple"}', delay=5.0), "q", []))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
