"""Query_Rewriter 单元测试：假 LLM 客户端，不发真实网络请求（需求 8.1–8.3、8.5）。"""

from __future__ import annotations

import asyncio
import json
import logging

import pytest

from app.agents.history import Turn
from app.agents.rewriter import (
    QueryRewriteError,
    build_messages,
    parse_rewrites,
    rewrite_and_assemble,
    rewrite_queries,
)
from app.llm.errors import LLMError, LLMErrorKind
from app.retrieval.query_assembly import QueryItem


class FakeLLM:
    """脚本化假客户端：reply 为字符串则返回，为异常则抛出；delay 模拟慢响应。"""

    def __init__(self, reply: object = "", delay: float = 0.0) -> None:
        self.reply = reply
        self.delay = delay
        self.calls: list[dict] = []

    async def complete(self, messages, **kwargs) -> str:
        self.calls.append({"messages": list(messages), **kwargs})
        if self.delay:
            await asyncio.sleep(self.delay)
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply  # type: ignore[return-value]


def js(*queries: str, **extra: object) -> str:
    return json.dumps({"queries": list(queries), **extra}, ensure_ascii=False)


HISTORY = [Turn("什么是 useEffect？", "useEffect 是 React 的副作用 Hook。")]


async def test_normal_rewrite_assembles_original_plus_rewrites() -> None:
    llm = FakeLLM(js("useEffect 清理函数", "React useEffect cleanup 用法"))
    result = await rewrite_and_assemble(llm, "它怎么清理？", HISTORY)
    assert not result.degraded and result.reason is None
    assert result.queries == [
        QueryItem("它怎么清理？", "original"),
        QueryItem("useEffect 清理函数", "rewrite"),
        QueryItem("React useEffect cleanup 用法", "rewrite"),
    ]


async def test_call_parameters() -> None:
    llm = FakeLLM(js("a"))
    await rewrite_queries(llm, "q", HISTORY)
    call = llm.calls[0]
    assert call["timeout"] == 10.0 and call["json_mode"] is True and call["retry"] is False
    assert call["messages"][0]["role"] == "system"


async def test_raw_strings_returned_without_filtering() -> None:
    long = "x" * 300
    llm = FakeLLM(js("a", "a", long, "b"))
    assert await rewrite_queries(llm, "q", HISTORY) == ["a", "a", long, "b"]


async def test_more_than_two_and_too_long_filtered_by_assembly() -> None:
    long = "x" * 201
    llm = FakeLLM(js(long, "r1", "r1", "r2", "r3"))
    result = await rewrite_and_assemble(llm, "q", HISTORY)
    assert [i.text for i in result.queries] == ["q", "r1", "r2"]
    assert not result.degraded


async def test_rewrite_equal_to_original_not_degraded() -> None:
    result = await rewrite_and_assemble(FakeLLM(js("q")), "q", HISTORY)
    assert result.queries == [QueryItem("q", "original")] and not result.degraded


@pytest.mark.parametrize("reply", [js(), js("", "   "), json.dumps({"queries": [None, 3]}), js("")])
async def test_all_empty_raises_and_degrades(reply: str) -> None:
    with pytest.raises(QueryRewriteError) as ei:
        await rewrite_queries(FakeLLM(reply), "q", HISTORY)
    assert ei.value.reason == "empty"
    result = await rewrite_and_assemble(FakeLLM(reply), "q", HISTORY)
    assert result.degraded and result.reason == "empty"
    assert result.queries == [QueryItem("q", "original")]


@pytest.mark.parametrize("reply", ["not json", "", "[1, 2]", '{"foo": 1}', '{"queries": 5}', '{"queries": {"a": 1}}'])
async def test_invalid_json_raises_and_degrades(reply: str) -> None:
    with pytest.raises(QueryRewriteError) as ei:
        await rewrite_queries(FakeLLM(reply), "q", HISTORY)
    assert ei.value.reason == "invalid_json"
    result = await rewrite_and_assemble(FakeLLM(reply), "q", HISTORY)
    assert result.degraded and result.reason == "invalid_json"
    assert result.queries == [QueryItem("q", "original")]


def test_parse_tolerates_code_fence_and_extra_fields() -> None:
    fenced = "```json\n" + js("a", "b", note="x", extra={"k": 1}) + "\n```"
    assert parse_rewrites(fenced) == ["a", "b"]
    assert parse_rewrites("```\n" + js("a") + "\n```") == ["a"]
    assert parse_rewrites("好的，结果如下：" + js("a") + " 完毕") == ["a"]
    assert parse_rewrites('{"queries": "single"}') == ["single"]
    assert parse_rewrites(json.dumps({"queries": ["a", 1, None, "b"]})) == ["a", "b"]


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (LLMError(LLMErrorKind.AUTH, "bad key"), "llm_error"),
        (LLMError(LLMErrorKind.NETWORK, "down"), "llm_error"),
        (LLMError(LLMErrorKind.TIMEOUT, "slow"), "timeout"),
        (RuntimeError("boom"), "llm_error"),
    ],
)
async def test_llm_errors_degrade_and_log(error: Exception, reason: str, caplog: pytest.LogCaptureFixture) -> None:
    with pytest.raises(QueryRewriteError) as ei:
        await rewrite_queries(FakeLLM(error), "q", HISTORY)
    assert ei.value.reason == reason
    with caplog.at_level(logging.WARNING, logger="agents.rewriter"):
        result = await rewrite_and_assemble(FakeLLM(error), "q", HISTORY)
    assert result.degraded and result.reason == reason
    assert result.queries == [QueryItem("q", "original")]
    assert any(f"reason={reason}" in r.getMessage() for r in caplog.records)


async def test_timeout_is_injectable() -> None:
    llm = FakeLLM(js("a"), delay=1.0)
    with pytest.raises(QueryRewriteError) as ei:
        await rewrite_queries(llm, "q", HISTORY, timeout=0.05)
    assert ei.value.reason == "timeout"
    assert llm.calls[0]["timeout"] == 0.05
    result = await rewrite_and_assemble(FakeLLM(js("a"), delay=1.0), "q", HISTORY, timeout=0.05)
    assert result.degraded and result.reason == "timeout"
    assert result.queries == [QueryItem("q", "original")]


async def test_first_turn_has_no_history_in_messages() -> None:
    llm = FakeLLM(js("a"))
    await rewrite_queries(llm, "怎么配置 vite proxy", [])
    user = llm.calls[0]["messages"][1]["content"]
    assert "怎么配置 vite proxy" in user
    assert "用户：" not in user and "助手：" not in user
    assert "无，这是本会话的第一条消息" in user


async def test_history_included_limited_to_last_10_turns_and_no_cross_session_state() -> None:
    turns = [Turn(f"问题{i}", f"回答{i}") for i in range(12)]
    msgs = build_messages("它是什么", turns)
    user = msgs[1]["content"]
    assert "用户：问题0\n" not in user and "用户：问题1\n" not in user and "用户：问题2\n" in user and "助手：回答11" in user
    assert user.rstrip().endswith("用户最新问题：它是什么")

    # 同一个 llm 先带历史再首轮：第二次调用不得残留第一次的历史（不跨会话）
    llm = FakeLLM(js("a"))
    await rewrite_queries(llm, "q1", [Turn("会话A的秘密话题", "答")])
    await rewrite_queries(llm, "q2", [])
    assert "会话A的秘密话题" not in llm.calls[1]["messages"][1]["content"]


def test_long_history_messages_are_clipped() -> None:
    user = build_messages("q", [Turn("u", "z" * 5000)])[1]["content"]
    assert len(user) < 1000
