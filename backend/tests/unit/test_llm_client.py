"""LLMClient 单元测试：用 ``MockTransport`` 模拟 DeepSeek 服务，不发起真实网络请求。

注意：openai 3.x 的 HTTP 层是 ``httpx2``（非 ``httpx``），注入的 ``http_client`` 必须来自 ``httpx2``。
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable

import httpx2
import pytest

from app.llm.client import LLMClient, LLMConfig
from app.llm.errors import (
    ConnectionTestCategory,
    LLMError,
    LLMErrorKind,
    kind_from_status,
    to_llm_error,
)

SECRET = "sk-test-SECRET-1234567890abcd"
BASE_URL = "https://api.example.test/v1"
MODEL = "deepseek-chat"
MESSAGES = [{"role": "user", "content": "你好"}]


class FakeSleep:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


class Server:
    """记录请求并按脚本应答的假服务。``script`` 的每一项是 ``handler(request) -> Response | 抛异常``。"""

    def __init__(self, *script: Callable[[httpx2.Request], httpx2.Response]) -> None:
        self.script = list(script)
        self.requests: list[httpx2.Request] = []

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        h = self.script[min(len(self.requests) - 1, len(self.script) - 1)]
        result = h(request)
        if asyncio.iscoroutine(result):
            result = await result
        return result

    def client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self))


def completion_response(content: str = "答复") -> Callable[[httpx2.Request], httpx2.Response]:
    body = {
        "id": "c1",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL,
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
    }
    return lambda req: httpx2.Response(200, json=body)


def error_response(status: int, message: str = "oops", code: str | None = None) -> Callable[[httpx2.Request], httpx2.Response]:
    body = {"error": {"message": message, "type": "t", "param": None, "code": code}}
    return lambda req: httpx2.Response(status, json=body)


def raising(exc: Exception) -> Callable[[httpx2.Request], httpx2.Response]:
    def h(req: httpx2.Request) -> httpx2.Response:
        raise exc

    return h


def sse_chunk(content: str | None, role: str | None = None) -> str:
    delta: dict[str, str] = {}
    if role:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    payload = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class ByteStream(httpx2.AsyncByteStream):
    """按步骤产出 SSE 字节：字符串 → 产出；数字 → 等待秒数；异常 → 抛出。"""

    def __init__(self, *steps: object) -> None:
        self.steps = steps
        self.closed = False

    async def __aiter__(self):  # type: ignore[override]
        for step in self.steps:
            if isinstance(step, BaseException):
                raise step
            if isinstance(step, (int, float)):
                await asyncio.sleep(step)
            else:
                yield str(step).encode()

    async def aclose(self) -> None:
        self.closed = True


def stream_response(*steps: object) -> Callable[[httpx2.Request], httpx2.Response]:
    return lambda req: httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=ByteStream(*steps))


def make_client(
    server: Server, config: LLMConfig | None = None, sleep: FakeSleep | None = None
) -> tuple[LLMClient, FakeSleep]:
    fake = sleep or FakeSleep()
    cfg = config or LLMConfig(SECRET, BASE_URL, MODEL)
    return LLMClient(lambda: cfg, sleep=fake, http_client=server.client()), fake


async def collect(agen) -> list[str]:  # noqa: ANN001
    return [x async for x in agen]


# --------------------------------------------------------------------------- 错误映射


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (401, LLMErrorKind.AUTH),
        (403, LLMErrorKind.AUTH),
        (402, LLMErrorKind.INSUFFICIENT_BALANCE),
        (429, LLMErrorKind.RATE_LIMIT),
        (400, LLMErrorKind.BAD_REQUEST),
        (422, LLMErrorKind.BAD_REQUEST),
        (404, LLMErrorKind.OTHER),
        (500, LLMErrorKind.OTHER),
        (503, LLMErrorKind.OTHER),
    ],
)
def test_kind_from_status(status: int, kind: LLMErrorKind) -> None:
    assert kind_from_status(status) is kind


def test_retryable_only_rate_limit_and_timeout() -> None:
    retryable = {k for k in LLMErrorKind if LLMError(k, "x").retryable}
    assert retryable == {LLMErrorKind.RATE_LIMIT, LLMErrorKind.TIMEOUT}


def test_display_categories() -> None:
    shown = {k: LLMError(k, "x").display_category for k in LLMErrorKind}
    assert shown[LLMErrorKind.AUTH] == "鉴权失败"
    assert shown[LLMErrorKind.INSUFFICIENT_BALANCE] == "余额不足"
    assert shown[LLMErrorKind.TIMEOUT] == "超时"
    assert shown[LLMErrorKind.RATE_LIMIT] == "限流"
    assert shown[LLMErrorKind.NETWORK] == "网络错误"


def test_to_llm_error_generic_exceptions() -> None:
    assert to_llm_error(TimeoutError()).kind is LLMErrorKind.TIMEOUT
    assert to_llm_error(httpx2.ReadTimeout("t")).kind is LLMErrorKind.TIMEOUT
    assert to_llm_error(httpx2.ReadError("r")).kind is LLMErrorKind.NETWORK
    assert to_llm_error(ConnectionResetError("c")).kind is LLMErrorKind.NETWORK
    assert to_llm_error(ValueError("boom")).kind is LLMErrorKind.OTHER


# --------------------------------------------------------------------------- complete


async def test_complete_success_and_request_shape() -> None:
    server = Server(completion_response("答复"))
    client, sleep = make_client(server)
    text = await client.complete(MESSAGES, timeout=5, json_mode=True, temperature=0)
    assert text == "答复"
    assert sleep.calls == []
    req = server.requests[0]
    assert str(req.url) == f"{BASE_URL}/chat/completions"
    assert req.headers["authorization"] == f"Bearer {SECRET}"
    body = json.loads(req.content)
    assert body["model"] == MODEL
    assert body["messages"] == MESSAGES
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0
    assert not body.get("stream")


async def test_complete_without_json_mode_omits_response_format() -> None:
    server = Server(completion_response())
    client, _ = make_client(server)
    await client.complete(MESSAGES, timeout=5)
    assert "response_format" not in json.loads(server.requests[0].content)


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (401, LLMErrorKind.AUTH),
        (403, LLMErrorKind.AUTH),
        (402, LLMErrorKind.INSUFFICIENT_BALANCE),
        (400, LLMErrorKind.BAD_REQUEST),
        (422, LLMErrorKind.BAD_REQUEST),
        (500, LLMErrorKind.OTHER),
        (503, LLMErrorKind.OTHER),
    ],
)
async def test_complete_non_retryable_errors(status: int, kind: LLMErrorKind) -> None:
    server = Server(error_response(status, "服务端原因", code="c1"))
    client, sleep = make_client(server)
    with pytest.raises(LLMError) as ei:
        await client.complete(MESSAGES, timeout=5)
    assert ei.value.kind is kind
    assert ei.value.status_code == status
    assert ei.value.message == "服务端原因"
    assert ei.value.code == "c1"
    assert len(server.requests) == 1 and sleep.calls == []


async def test_complete_rate_limit_retries_then_gives_last_error(caplog: pytest.LogCaptureFixture) -> None:
    server = Server(*[error_response(429, f"限流{i}") for i in range(10)])
    client, sleep = make_client(server)
    with caplog.at_level(logging.WARNING):
        with pytest.raises(LLMError) as ei:
            await client.complete(MESSAGES, timeout=5)
    assert ei.value.kind is LLMErrorKind.RATE_LIMIT
    assert ei.value.message == "限流3"  # 第 4 次（最后一次）尝试的错误
    assert len(server.requests) == 4
    assert sleep.calls == [1.0, 2.0, 4.0]
    assert len([r for r in caplog.records if r.levelno == logging.WARNING and r.name == "llm.retry"]) == 3
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1  # 整次调用只写一条 ERROR


async def test_complete_rate_limit_then_success() -> None:
    server = Server(error_response(429), error_response(429), completion_response("好"))
    client, sleep = make_client(server)
    assert await client.complete(MESSAGES, timeout=5) == "好"
    assert len(server.requests) == 3
    assert sleep.calls == [1.0, 2.0]


async def test_complete_sdk_timeout_is_retried() -> None:
    server = Server(raising(httpx2.ReadTimeout("slow")), completion_response("好"))
    client, sleep = make_client(server)
    assert await client.complete(MESSAGES, timeout=5) == "好"
    assert sleep.calls == [1.0]


async def test_complete_local_timeout_maps_to_timeout() -> None:
    async def hang(req: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(10)
        return httpx2.Response(200)

    server = Server(hang)
    client, sleep = make_client(server)
    with pytest.raises(LLMError) as ei:
        await client.complete(MESSAGES, timeout=0.05)
    assert ei.value.kind is LLMErrorKind.TIMEOUT
    assert len(server.requests) == 4 and sleep.calls == [1.0, 2.0, 4.0]


async def test_complete_retry_disabled() -> None:
    server = Server(error_response(429))
    client, sleep = make_client(server)
    with pytest.raises(LLMError) as ei:
        await client.complete(MESSAGES, timeout=5, retry=False)
    assert ei.value.kind is LLMErrorKind.RATE_LIMIT
    assert len(server.requests) == 1 and sleep.calls == []


async def test_complete_connection_error_is_network_not_retried() -> None:
    server = Server(raising(httpx2.ConnectError("refused")))
    client, sleep = make_client(server)
    with pytest.raises(LLMError) as ei:
        await client.complete(MESSAGES, timeout=5)
    assert ei.value.kind is LLMErrorKind.NETWORK
    assert len(server.requests) == 1 and sleep.calls == []


async def test_complete_without_api_key_fails_without_request() -> None:
    server = Server(completion_response())
    client, _ = make_client(server, LLMConfig("", BASE_URL, MODEL))
    with pytest.raises(LLMError) as ei:
        await client.complete(MESSAGES, timeout=5)
    assert ei.value.kind is LLMErrorKind.AUTH
    assert server.requests == []


async def test_config_is_read_on_every_call() -> None:
    """需求 2.11：保存设置后无需重建客户端，新配置立即生效。"""
    current = {"cfg": LLMConfig("key-one-1111", "https://a.test/v1", "model-a")}
    server = Server(completion_response())
    client = LLMClient(lambda: current["cfg"], sleep=FakeSleep(), http_client=server.client())
    await client.complete(MESSAGES, timeout=5)
    current["cfg"] = LLMConfig("key-two-2222", "https://b.test/v1", "model-b")
    await client.complete(MESSAGES, timeout=5)
    first, second = server.requests
    assert str(first.url) == "https://a.test/v1/chat/completions"
    assert first.headers["authorization"] == "Bearer key-one-1111"
    assert json.loads(first.content)["model"] == "model-a"
    assert str(second.url) == "https://b.test/v1/chat/completions"
    assert second.headers["authorization"] == "Bearer key-two-2222"
    assert json.loads(second.content)["model"] == "model-b"


# --------------------------------------------------------------------------- stream_chat


async def test_stream_chat_yields_text_deltas() -> None:
    server = Server(
        stream_response(sse_chunk(None, role="assistant"), sse_chunk("你"), sse_chunk("好"), "data: [DONE]\n\n")
    )
    client, sleep = make_client(server)
    assert await collect(client.stream_chat(MESSAGES, temperature=0.3)) == ["你", "好"]
    body = json.loads(server.requests[0].content)
    assert body["stream"] is True and body["temperature"] == 0.3
    assert sleep.calls == []


async def test_stream_chat_retries_before_first_chunk() -> None:
    server = Server(error_response(429), error_response(429), stream_response(sse_chunk("好"), "data: [DONE]\n\n"))
    client, sleep = make_client(server)
    assert await collect(client.stream_chat(MESSAGES)) == ["好"]
    assert len(server.requests) == 3
    assert sleep.calls == [1.0, 2.0]


async def test_stream_chat_first_chunk_timeout_is_retried() -> None:
    server = Server(stream_response(10, sse_chunk("x")))
    client, sleep = make_client(server)
    with pytest.raises(LLMError) as ei:
        await collect(client.stream_chat(MESSAGES, first_chunk_timeout=0.05))
    assert ei.value.kind is LLMErrorKind.TIMEOUT
    assert len(server.requests) == 4 and sleep.calls == [1.0, 2.0, 4.0]


async def test_stream_chat_no_retry_after_chunk_pushed() -> None:
    server = Server(stream_response(sse_chunk("你"), httpx2.ReadTimeout("mid")), stream_response(sse_chunk("不应到达")))
    client, sleep = make_client(server)
    got: list[str] = []
    with pytest.raises(LLMError) as ei:
        async for piece in client.stream_chat(MESSAGES):
            got.append(piece)
    assert got == ["你"]
    assert ei.value.kind is LLMErrorKind.TIMEOUT
    assert len(server.requests) == 1 and sleep.calls == []


async def test_stream_chat_inter_chunk_timeout_not_retried() -> None:
    server = Server(stream_response(sse_chunk("你"), 10, sse_chunk("好")))
    client, sleep = make_client(server)
    got: list[str] = []
    with pytest.raises(LLMError) as ei:
        async for piece in client.stream_chat(MESSAGES, chunk_timeout=0.05):
            got.append(piece)
    assert got == ["你"]
    assert ei.value.kind is LLMErrorKind.TIMEOUT
    assert len(server.requests) == 1 and sleep.calls == []


@pytest.mark.parametrize(
    ("status", "kind"),
    [(401, LLMErrorKind.AUTH), (402, LLMErrorKind.INSUFFICIENT_BALANCE), (400, LLMErrorKind.BAD_REQUEST)],
)
async def test_stream_chat_non_retryable_errors(status: int, kind: LLMErrorKind) -> None:
    server = Server(error_response(status))
    client, sleep = make_client(server)
    with pytest.raises(LLMError) as ei:
        await collect(client.stream_chat(MESSAGES))
    assert ei.value.kind is kind
    assert len(server.requests) == 1 and sleep.calls == []


async def test_stream_chat_early_stop_closes_stream() -> None:
    body = ByteStream(sse_chunk("你"), sse_chunk("好"), "data: [DONE]\n\n")
    server = Server(lambda req: httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=body))
    client, _ = make_client(server)
    agen = client.stream_chat(MESSAGES)
    assert await anext(agen) == "你"
    await agen.aclose()
    assert body.closed


# --------------------------------------------------------------------------- test_connection


async def test_connection_success() -> None:
    server = Server(completion_response("pong"))
    client, _ = make_client(server)
    result = await client.test_connection()
    assert result.ok and result.category is None and result.label == "连接成功"
    body = json.loads(server.requests[0].content)
    assert body["max_tokens"] == 1 and body["model"] == MODEL


async def test_connection_uses_explicit_config_over_provider() -> None:
    server = Server(completion_response())
    client, _ = make_client(server)
    result = await client.test_connection(api_key="typed-key-9999", base_url="https://typed.test/v1", model="typed-model")
    assert result.ok
    req = server.requests[0]
    assert str(req.url) == "https://typed.test/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer typed-key-9999"
    assert json.loads(req.content)["model"] == "typed-model"


@pytest.mark.parametrize("status", [401, 403])
async def test_connection_auth_failure(status: int) -> None:
    client, sleep = make_client(Server(error_response(status, "Authentication Fails")))
    r = await client.test_connection()
    assert not r.ok and r.category is ConnectionTestCategory.AUTH and r.label == "鉴权失败"
    assert sleep.calls == []


async def test_connection_missing_key_is_auth_failure_without_request() -> None:
    server = Server(completion_response())
    client, _ = make_client(server, LLMConfig("", BASE_URL, MODEL))
    r = await client.test_connection()
    assert r.category is ConnectionTestCategory.AUTH
    assert server.requests == []


async def test_connection_unreachable() -> None:
    server = Server(raising(httpx2.ConnectError("name resolution failed")))
    client, sleep = make_client(server)
    r = await client.test_connection()
    assert r.category is ConnectionTestCategory.UNREACHABLE and r.label == "服务地址不可达"
    assert len(server.requests) == 1 and sleep.calls == []


@pytest.mark.parametrize(
    ("status", "message", "code"),
    [
        (400, "Model Not Exist", None),
        (404, "The model `foo` does not exist", "model_not_found"),
        (404, "The model `foo` does not exist or you do not have access to it.", None),
        (422, "Invalid model name", None),
    ],
)
async def test_connection_model_not_found(status: int, message: str, code: str | None) -> None:
    client, _ = make_client(Server(error_response(status, message, code)))
    r = await client.test_connection()
    assert r.category is ConnectionTestCategory.MODEL_NOT_FOUND and r.label == "模型名称不存在"


async def test_connection_timeout() -> None:
    async def hang(req: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(10)
        return httpx2.Response(200)

    client, sleep = make_client(Server(hang))
    r = await client.test_connection(timeout=0.05)
    assert r.category is ConnectionTestCategory.TIMEOUT and r.label == "请求超时"
    assert r.elapsed_ms < 5000 and sleep.calls == []


async def test_connection_sdk_timeout_is_timeout_category() -> None:
    client, _ = make_client(Server(raising(httpx2.ReadTimeout("slow"))))
    r = await client.test_connection()
    assert r.category is ConnectionTestCategory.TIMEOUT


@pytest.mark.parametrize("status", [402, 429, 500])
async def test_connection_other_errors_carry_server_message(status: int) -> None:
    client, sleep = make_client(Server(error_response(status, "服务返回的信息")))
    r = await client.test_connection()
    assert r.category is ConnectionTestCategory.OTHER and r.label == "其他错误"
    assert r.message == "服务返回的信息"
    assert sleep.calls == []  # 测试连接不退避重试


async def test_connection_default_timeout_is_15_seconds() -> None:
    from app.llm.client import TEST_CONNECTION_TIMEOUT

    assert TEST_CONNECTION_TIMEOUT == 15.0


# --------------------------------------------------------------------------- 日志与脱敏


async def test_error_log_fields_and_no_api_key_plaintext(caplog: pytest.LogCaptureFixture) -> None:
    # 服务端在报错里回显了完整 Key，日志、异常信息、测试连接结果都不能出现明文
    echoed = f"Incorrect API key provided: {SECRET}"
    server = Server(error_response(401, echoed, code="invalid_api_key"))
    client, _ = make_client(server)
    with caplog.at_level(logging.INFO):
        with pytest.raises(LLMError) as ei:
            await client.complete(MESSAGES, timeout=5, call_type="evaluation")
        r = await client.test_connection()
        with pytest.raises(LLMError) as ei2:
            await collect(client.stream_chat(MESSAGES))

    errors = [rec for rec in caplog.records if rec.levelno == logging.ERROR]
    assert len(errors) == 3
    text = errors[0].getMessage()
    for field in ("call_type=evaluation", f"base_url={BASE_URL}", f"model={MODEL}", "error_code=invalid_api_key", "elapsed_ms="):
        assert field in text
    assert "********abcd" in text  # 掩码形式：8 个 * + 末 4 位

    assert SECRET not in caplog.text
    assert SECRET not in ei.value.message and SECRET not in str(ei.value)
    assert SECRET not in ei2.value.message
    assert SECRET not in r.message


async def test_timeout_error_log_has_call_type_and_no_key(caplog: pytest.LogCaptureFixture) -> None:
    server = Server(raising(httpx2.ReadTimeout(f"timeout while sending {SECRET}")))
    client, _ = make_client(server)
    with caplog.at_level(logging.INFO):
        with pytest.raises(LLMError):
            await client.complete(MESSAGES, timeout=5, call_type="router")
    assert "call_type=router" in caplog.text
    assert SECRET not in caplog.text


async def test_connection_error_message_redacts_key(caplog: pytest.LogCaptureFixture) -> None:
    server = Server(raising(httpx2.ConnectError(f"cannot connect with {SECRET}")))
    client, _ = make_client(server)
    with caplog.at_level(logging.INFO):
        r = await client.test_connection()
    assert SECRET not in r.message and SECRET not in caplog.text
