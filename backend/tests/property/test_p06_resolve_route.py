"""属性测试：路由解析（Property 6）。

**Validates: Requirements 4.1, 4.2, 4.4, 4.5, 4.6**

用假 LLM（不访问网络）覆盖 Router 输出 ``simple`` / ``complex`` / 任意其他字符串 / 调用异常 / 超时
与"强制检索"开关的全部组合，同时检查纯函数 ``resolve_route`` 与 ``route_message``。
"回答路径"由测试内的最小管线模拟：路由为 complex 时才调用假检索器，路径标签为 ``kb`` 当且仅当检索被调用。
预言独立于被测代码：只依赖设计文档中的规则，不引用被测模块的内部常量。
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Optional

from hypothesis import given, settings
from hypothesis import strategies as st

from app.agents.router import RouteDecision, resolve_route, route_message
from app.llm.errors import LLMError, LLMErrorKind

VALID = ("simple", "complex")
FAILURES = ("failed", "timeout", "invalid")


# ---------------------------------------------------------------------------
# 假 LLM / 假检索器
# ---------------------------------------------------------------------------


class FakeRouterLLM:
    """按脚本返回文本、抛出异常或挂起（用于超时），并记录调用次数。"""

    def __init__(self, reply: Any) -> None:
        self.reply = reply
        self.calls = 0

    async def complete(self, messages, **kwargs) -> str:  # noqa: ANN001
        self.calls += 1
        if self.reply == "__hang__":
            await asyncio.sleep(30)
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply


class FakeRetriever:
    def __init__(self) -> None:
        self.calls = 0

    async def search(self, query: str) -> list[str]:
        self.calls += 1
        return []


@dataclass(frozen=True)
class Outcome:
    decision: RouteDecision
    router_calls: int
    retriever_calls: int
    answer_path: str


async def run_pipeline(reply: Any, force: bool, timeout: float = 0.05) -> Outcome:
    """最小管线：路由 → complex 时检索 → 标注回答路径。"""
    llm = FakeRouterLLM(reply)
    retriever = FakeRetriever()
    decision = await route_message(llm, "问题", [], force=force, timeout=timeout)
    if decision.route == "complex":
        await retriever.search("问题")
    path = "kb" if retriever.calls > 0 else "direct"
    return Outcome(decision, llm.calls, retriever.calls, path)


# ---------------------------------------------------------------------------
# 策略
# ---------------------------------------------------------------------------

# 任意其他字符串：排除去空白、忽略大小写后等于合法取值的文本（是否容忍这类变体不属于本属性）
other_text = st.text(max_size=40).filter(lambda s: s.strip().lower() not in VALID)

# 路由器的"文本输出"：合法取值 / 任意 JSON 取值 / 完全非 JSON 的任意字符串
router_text_output = st.one_of(
    st.sampled_from(VALID).map(lambda v: (json.dumps({"route": v}), v)),
    other_text.map(lambda s: (json.dumps({"route": s}), None)),
    other_text.map(lambda s: (s, None)),
)

# 调用异常：任意异常实例，其中 timeout 类需映射为 timeout，其余为 failed
exception_output = st.one_of(
    st.sampled_from([RuntimeError("boom"), ValueError("bad"), ConnectionError("net"), OSError("io")]).map(
        lambda e: (e, "failed")
    ),
    st.sampled_from([k for k in LLMErrorKind if k != LLMErrorKind.TIMEOUT]).map(
        lambda k: (LLMError(k, "x"), "failed")
    ),
    st.just((LLMError(LLMErrorKind.TIMEOUT, "x"), "timeout")),
    st.just((TimeoutError(), "timeout")),
)


def _assert_valid_decision(d: RouteDecision) -> None:
    assert d.route in VALID
    assert d.route_source in ("router", "forced", "fallback")
    assert (d.route_failure is not None) == (d.route_source == "fallback")
    if d.route_failure is not None:
        assert d.route_failure in FAILURES


# ---------------------------------------------------------------------------
# 纯函数 resolve_route
# ---------------------------------------------------------------------------


@given(
    result=st.one_of(
        st.sampled_from(VALID),
        st.text(max_size=40),
        st.none(),
        st.integers(),
        exception_output.map(lambda t: t[0]),
    ),
    force=st.booleans(),
)
@settings(max_examples=200, deadline=None)
def test_resolve_route_total_and_forced(result: object, force: bool) -> None:
    d = resolve_route(result, force)
    _assert_valid_decision(d)
    if force:
        assert d == RouteDecision("complex", "forced", None)


@given(result=st.sampled_from(VALID))
def test_resolve_route_valid_values(result: str) -> None:
    assert resolve_route(result, False) == RouteDecision(result, "router", None)  # type: ignore[arg-type]


@given(result=other_text)
@settings(max_examples=100)
def test_resolve_route_invalid_strings(result: str) -> None:
    assert resolve_route(result, False) == RouteDecision("complex", "fallback", "invalid")


@given(case=exception_output)
def test_resolve_route_exceptions(case: tuple[BaseException, str]) -> None:
    exc, failure = case
    assert resolve_route(exc, False) == RouteDecision("complex", "fallback", failure)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 经假 LLM 的 route_message + 回答路径
# ---------------------------------------------------------------------------


@given(output=router_text_output, force=st.booleans())
@settings(max_examples=100, deadline=None)
def test_route_message_text_outputs(output: tuple[str, Optional[str]], force: bool) -> None:
    reply, expected_route = output
    o = asyncio.run(run_pipeline(reply, force))
    _assert_valid_decision(o.decision)
    if force:
        assert o.decision == RouteDecision("complex", "forced", None)
        assert o.router_calls == 0
        assert o.retriever_calls == 1 and o.answer_path == "kb"
    elif expected_route == "simple":
        assert o.decision == RouteDecision("simple", "router", None)
        assert o.router_calls == 1 and o.retriever_calls == 0 and o.answer_path == "direct"
    elif expected_route == "complex":
        assert o.decision == RouteDecision("complex", "router", None)
        assert o.retriever_calls == 1 and o.answer_path == "kb"
    else:
        assert o.decision == RouteDecision("complex", "fallback", "invalid")
        assert o.retriever_calls == 1 and o.answer_path == "kb"


@given(case=exception_output, force=st.booleans())
@settings(max_examples=60, deadline=None)
def test_route_message_exceptions(case: tuple[BaseException, str], force: bool) -> None:
    exc, failure = case
    o = asyncio.run(run_pipeline(exc, force))
    _assert_valid_decision(o.decision)
    if force:
        assert o.decision == RouteDecision("complex", "forced", None)
        assert o.router_calls == 0
    else:
        assert o.decision == RouteDecision("complex", "fallback", failure)  # type: ignore[arg-type]
        assert o.router_calls == 1
    assert o.retriever_calls == 1 and o.answer_path == "kb"


@given(force=st.booleans())
@settings(max_examples=6, deadline=None)
def test_route_message_hang_times_out(force: bool) -> None:
    o = asyncio.run(run_pipeline("__hang__", force, timeout=0.02))
    if force:
        assert o.decision == RouteDecision("complex", "forced", None)
        assert o.router_calls == 0
    else:
        assert o.decision == RouteDecision("complex", "fallback", "timeout")
        assert o.router_calls == 1
    assert o.retriever_calls == 1 and o.answer_path == "kb"
