"""属性测试：外部模型调用的重试与退避（Property 44）。

用假 sleep（只记录等待秒数，不真正等待）和脚本化的假调用（不访问网络）：
- 每次尝试按脚本依次产生：成功、鉴权失败（401）、余额不足（402）、请求参数错误（400 / 422）、
  限流（429）、超时（SDK 超时 / ``TimeoutError``）；脚本耗尽后返回成功；
- "是否已推送过回复片段"在第 k 次尝试之后变为真（k 可为 None 表示始终未推送，0 表示一开始就已推送）；
- 同时覆盖 ``call_with_retry`` 本体与经 ``LLMClient.complete`` 的调用路径。

参考模型：仅当错误为限流 / 超时、尚未推送回复片段且已重试次数 < 3 时重试，等待 1、2、4 秒。

**Validates: Requirements 20.4, 20.5, 20.6**
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import httpx
import openai
from hypothesis import given, settings
from hypothesis import strategies as st

from app.llm.client import LLMClient
from app.llm.errors import LLMError, LLMErrorKind
from app.llm.retry import RETRY_DELAYS, call_with_retry, retry_delay

SUCCESS = "success"
NON_RETRYABLE = ("auth", "balance", "bad_request_400", "bad_request_422")
RETRYABLE = ("rate_limit", "timeout_sdk", "timeout_builtin")

EXPECTED_KIND = {
    "auth": LLMErrorKind.AUTH,
    "balance": LLMErrorKind.INSUFFICIENT_BALANCE,
    "bad_request_400": LLMErrorKind.BAD_REQUEST,
    "bad_request_422": LLMErrorKind.BAD_REQUEST,
    "rate_limit": LLMErrorKind.RATE_LIMIT,
    "timeout_sdk": LLMErrorKind.TIMEOUT,
    "timeout_builtin": LLMErrorKind.TIMEOUT,
}
STATUS = {"auth": 401, "balance": 402, "bad_request_400": 400, "bad_request_422": 422, "rate_limit": 429}

_REQUEST = httpx.Request("POST", "http://fake.invalid/v1/chat/completions")


def _status_error(status: int, message: str) -> openai.APIStatusError:
    response = httpx.Response(status, request=_REQUEST, json={"error": {"message": message}})
    cls = {
        400: openai.BadRequestError,
        401: openai.AuthenticationError,
        422: openai.UnprocessableEntityError,
        429: openai.RateLimitError,
    }.get(status, openai.APIStatusError)
    return cls(message, response=response, body={"message": message})


def _make_exception(token: str, index: int) -> Exception:
    """第 ``index`` 次尝试的失败；服务端消息带序号，便于核对"返回的是哪一次的错误"。"""
    message = f"attempt-{index}-{token}"
    if token == "timeout_sdk":
        return openai.APITimeoutError(request=_REQUEST)
    if token == "timeout_builtin":
        return TimeoutError(message)
    return _status_error(STATUS[token], message)


outcomes_st = st.lists(
    st.sampled_from([SUCCESS, *NON_RETRYABLE, *RETRYABLE]),
    min_size=0,
    max_size=8,
)
# 在第 k 次尝试之后"已推送回复片段"；None 表示从未推送，0 表示调用前就已推送
emitted_after_st = st.one_of(st.none(), st.integers(min_value=0, max_value=6))


@dataclass
class _Expected:
    result: str | None = None  # 成功时的返回值
    error_index: int | None = None  # 失败时对应的尝试序号（1 起）
    calls: int = 0
    sleeps: list[float] = field(default_factory=list)


def _model(script: list[str], emitted_after: int | None) -> _Expected:
    """参考模型：直接按 Property 44 的文字描述推演。"""
    exp = _Expected()
    retries = 0
    while True:
        exp.calls += 1
        token = script[exp.calls - 1] if exp.calls <= len(script) else SUCCESS
        if token == SUCCESS:
            exp.result = f"ok-{exp.calls}"
            return exp
        emitted = emitted_after is not None and exp.calls >= emitted_after
        if token in RETRYABLE and not emitted and retries < 3:
            exp.sleeps.append((1.0, 2.0, 4.0)[retries])
            retries += 1
            continue
        exp.error_index = exp.calls
        return exp


class _Script:
    """脚本化的假外部调用与假 sleep。"""

    def __init__(self, script: list[str], emitted_after: int | None) -> None:
        self.script = script
        self.emitted_after = emitted_after
        self.calls = 0
        self.sleeps: list[float] = []
        self.sleep_calls_at: list[int] = []  # 每次 sleep 发生时已进行的尝试次数

    async def op(self) -> str:
        self.calls += 1
        token = self.script[self.calls - 1] if self.calls <= len(self.script) else SUCCESS
        if token == SUCCESS:
            return f"ok-{self.calls}"
        raise _make_exception(token, self.calls)

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.sleep_calls_at.append(self.calls)

    def emitted(self) -> bool:
        return self.emitted_after is not None and self.calls >= self.emitted_after


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


class _capture:
    """临时挂接日志处理器（避免 hypothesis 与函数级 fixture 的冲突）。"""

    def __init__(self, name: str) -> None:
        self.logger = logging.getLogger(name)
        self.handler = _ListHandler()
        self._old_level = self.logger.level

    def __enter__(self) -> _ListHandler:
        self.logger.addHandler(self.handler)
        self.logger.setLevel(logging.DEBUG)
        return self.handler

    def __exit__(self, *exc: Any) -> None:
        self.logger.removeHandler(self.handler)
        self.logger.setLevel(self._old_level)


def _check(
    exp: _Expected,
    fake: _Script,
    outcome: str | LLMError,
    warnings: list[logging.LogRecord],
    script: list[str],
) -> None:
    # 尝试次数与等待序列
    assert fake.calls == exp.calls
    assert fake.calls <= 4  # 首次 + 最多 3 次重试
    assert fake.sleeps == exp.sleeps
    assert fake.sleeps == list(RETRY_DELAYS[: len(fake.sleeps)])
    # 每次等待发生在对应失败的尝试之后、下一次尝试之前（成功后不再等待）
    assert fake.sleep_calls_at == list(range(1, len(fake.sleeps) + 1))
    # 每次重试一条含序号的 WARN 日志
    assert [r.levelno for r in warnings] == [logging.WARNING] * len(exp.sleeps)
    for i, record in enumerate(warnings, start=1):
        assert f"第 {i}/3 次重试" in record.getMessage()

    if exp.result is not None:
        assert outcome == exp.result
        return

    assert isinstance(outcome, LLMError)
    assert exp.error_index is not None
    token = script[exp.error_index - 1]
    # 返回的是最后一次（即终止重试的那次）错误的类型与原因
    assert outcome.kind is EXPECTED_KIND[token]
    assert outcome.attempts == exp.calls
    if token in STATUS:
        assert outcome.status_code == STATUS[token]
        assert outcome.message == f"attempt-{exp.error_index}-{token}"
    else:
        assert outcome.message  # 超时类错误带有原因说明
    # 不可重试的错误立即返回：不产生任何等待
    if token in NON_RETRYABLE:
        assert fake.calls == exp.error_index
        assert len(fake.sleeps) == exp.error_index - 1


@settings(max_examples=300, deadline=None)
@given(script=outcomes_st, emitted_after=emitted_after_st)
def test_call_with_retry_follows_policy(script: list[str], emitted_after: int | None) -> None:
    """**Validates: Requirements 20.4, 20.5, 20.6**"""
    exp = _model(script, emitted_after)
    fake = _Script(script, emitted_after)

    async def run() -> str | LLMError:
        try:
            return await call_with_retry(fake.op, sleep=fake.sleep, emitted=fake.emitted)
        except LLMError as err:
            return err

    with _capture("llm.retry") as handler:
        outcome = asyncio.run(run())
    _check(exp, fake, outcome, handler.records, script)


@settings(max_examples=150, deadline=None)
@given(script=outcomes_st)
def test_complete_path_follows_policy(script: list[str]) -> None:
    """经 ``LLMClient.complete`` 的路径：同一重试策略，且仍写 ERROR 日志、不访问网络。

    **Validates: Requirements 20.4, 20.5, 20.6**
    """
    exp = _model(script, None)
    fake = _Script(script, None)

    class _Client(LLMClient):
        async def _complete_once(self, cfg: Any, kwargs: dict[str, Any], timeout: float) -> str:
            return await fake.op()

    cfg = SimpleNamespace(api_key="sk-test-key", base_url="http://fake.invalid/v1", model="m")
    client = _Client(lambda: cfg, sleep=fake.sleep)

    async def run() -> str | LLMError:
        try:
            return await client.complete([{"role": "user", "content": "hi"}], timeout=5)
        except LLMError as err:
            return err

    with _capture("llm.retry") as handler:
        outcome = asyncio.run(run())
    _check(exp, fake, outcome, handler.records, script)


@settings(max_examples=200, deadline=None)
@given(
    kind=st.sampled_from(list(LLMErrorKind)),
    retries_done=st.integers(min_value=0, max_value=6),
    emitted=st.booleans(),
)
def test_retry_delay_pure_rule(kind: LLMErrorKind, retries_done: int, emitted: bool) -> None:
    """纯函数规则：仅限流 / 超时、未推送片段且已重试 < 3 次时给出 1、2、4 秒。

    **Validates: Requirements 20.4, 20.5**
    """
    delay = retry_delay(LLMError(kind, "x"), retries_done, emitted)
    if kind in (LLMErrorKind.RATE_LIMIT, LLMErrorKind.TIMEOUT) and not emitted and retries_done < 3:
        assert delay == (1.0, 2.0, 4.0)[retries_done]
    else:
        assert delay is None
