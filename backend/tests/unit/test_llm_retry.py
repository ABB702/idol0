"""call_with_retry 单元测试：假 sleep（虚拟时间）+ 假调用（需求 20.4–20.6）。"""

from __future__ import annotations

import logging

import pytest

from app.llm.errors import LLMError, LLMErrorKind
from app.llm.retry import MAX_RETRIES, RETRY_DELAYS, call_with_retry, retry_delay


class FakeSleep:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


class ScriptedOp:
    """按脚本依次抛出错误 / 返回结果的假调用。脚本元素为 LLMError（抛出）或其他值（返回）。"""

    def __init__(self, *script: object) -> None:
        self.script = list(script)
        self.calls = 0

    async def __call__(self) -> object:
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, BaseException):
            raise item
        return item


def err(kind: LLMErrorKind, msg: str = "x") -> LLMError:
    return LLMError(kind, msg)


def test_constants() -> None:
    assert RETRY_DELAYS == (1.0, 2.0, 4.0)
    assert MAX_RETRIES == 3


@pytest.mark.parametrize("kind", [LLMErrorKind.RATE_LIMIT, LLMErrorKind.TIMEOUT])
async def test_retry_sequence_then_success(kind: LLMErrorKind, caplog: pytest.LogCaptureFixture) -> None:
    sleep = FakeSleep()
    op = ScriptedOp(err(kind), err(kind), err(kind), "ok")
    with caplog.at_level(logging.WARNING, logger="llm.retry"):
        result = await call_with_retry(op, sleep=sleep, call_type="chat")
    assert result == "ok"
    assert op.calls == 4
    assert sleep.calls == [1.0, 2.0, 4.0]
    warns = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 3
    for i, rec in enumerate(warns, start=1):
        assert f"第 {i}/3 次重试" in rec.getMessage()


async def test_success_first_try_no_retry() -> None:
    sleep = FakeSleep()
    op = ScriptedOp("ok")
    assert await call_with_retry(op, sleep=sleep) == "ok"
    assert op.calls == 1 and sleep.calls == []


async def test_stops_after_three_retries_and_returns_last_error(caplog: pytest.LogCaptureFixture) -> None:
    sleep = FakeSleep()
    errors = [err(LLMErrorKind.RATE_LIMIT, f"e{i}") for i in range(6)]
    op = ScriptedOp(*errors)
    with caplog.at_level(logging.WARNING, logger="llm.retry"):
        with pytest.raises(LLMError) as ei:
            await call_with_retry(op, sleep=sleep)
    assert op.calls == 4  # 1 次初始 + 3 次重试
    assert sleep.calls == [1.0, 2.0, 4.0]
    assert ei.value is errors[3]  # 最后一次错误
    assert ei.value.kind is LLMErrorKind.RATE_LIMIT
    assert ei.value.attempts == 4
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 3


async def test_mixed_retryable_errors_then_last_error() -> None:
    sleep = FakeSleep()
    last = err(LLMErrorKind.TIMEOUT, "last")
    op = ScriptedOp(err(LLMErrorKind.RATE_LIMIT), err(LLMErrorKind.TIMEOUT), err(LLMErrorKind.RATE_LIMIT), last)
    with pytest.raises(LLMError) as ei:
        await call_with_retry(op, sleep=sleep)
    assert ei.value is last
    assert sleep.calls == [1.0, 2.0, 4.0]


@pytest.mark.parametrize(
    "kind",
    [
        LLMErrorKind.AUTH,
        LLMErrorKind.INSUFFICIENT_BALANCE,
        LLMErrorKind.BAD_REQUEST,
        LLMErrorKind.NETWORK,
        LLMErrorKind.OTHER,
    ],
)
async def test_non_retryable_kinds_fail_immediately(kind: LLMErrorKind, caplog: pytest.LogCaptureFixture) -> None:
    sleep = FakeSleep()
    e = err(kind, "reason")
    op = ScriptedOp(e, "ok")
    with caplog.at_level(logging.WARNING, logger="llm.retry"):
        with pytest.raises(LLMError) as ei:
            await call_with_retry(op, sleep=sleep)
    assert ei.value is e and ei.value.kind is kind and ei.value.message == "reason"
    assert op.calls == 1
    assert sleep.calls == []
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.parametrize("kind", [LLMErrorKind.RATE_LIMIT, LLMErrorKind.TIMEOUT])
async def test_no_retry_once_chunks_emitted(kind: LLMErrorKind) -> None:
    sleep = FakeSleep()
    e = err(kind)
    op = ScriptedOp(e, "ok")
    with pytest.raises(LLMError) as ei:
        await call_with_retry(op, sleep=sleep, emitted=lambda: True)
    assert ei.value is e
    assert op.calls == 1 and sleep.calls == []


async def test_emitted_flag_is_checked_on_every_failure() -> None:
    """第一次失败时尚未推送 → 重试；第二次失败前已推送 → 不再重试。"""
    sleep = FakeSleep()
    state = {"emitted": False}
    calls = 0

    async def op() -> str:
        nonlocal calls
        calls += 1
        if calls == 2:
            state["emitted"] = True
        raise err(LLMErrorKind.RATE_LIMIT, f"e{calls}")

    with pytest.raises(LLMError) as ei:
        await call_with_retry(op, sleep=sleep, emitted=lambda: state["emitted"])
    assert calls == 2
    assert sleep.calls == [1.0]
    assert ei.value.message == "e2"


async def test_non_llm_exceptions_are_mapped() -> None:
    sleep = FakeSleep()

    async def op() -> str:
        raise TimeoutError()

    with pytest.raises(LLMError) as ei:
        await call_with_retry(op, sleep=sleep)
    assert ei.value.kind is LLMErrorKind.TIMEOUT
    assert sleep.calls == [1.0, 2.0, 4.0]


def test_retry_delay_pure_function() -> None:
    rl = err(LLMErrorKind.RATE_LIMIT)
    assert [retry_delay(rl, n) for n in range(5)] == [1.0, 2.0, 4.0, None, None]
    assert retry_delay(rl, 0, emitted=True) is None
    assert retry_delay(err(LLMErrorKind.AUTH), 0) is None
    assert retry_delay(err(LLMErrorKind.TIMEOUT), 2) == 4.0
