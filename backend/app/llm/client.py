"""DeepSeek（OpenAI 兼容协议）对话客户端（需求 3.8、2.7–2.9、2.11、20.3–20.6）。

- 使用 ``AsyncOpenAI(max_retries=0)``，重试由应用自己控制（见 :mod:`app.llm.retry`）。
- 配置（api_key、base_url、model）通过提供者函数在**每次调用时**读取，保存设置后新配置立即生效。
  SDK 客户端为轻量对象，每次调用按当前配置构造，共用同一个 HTTP 连接池。
- 失败写 ERROR 日志（调用类型、服务地址、模型名、错误码、错误信息、耗时毫秒），API Key 一律脱敏。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import openai
from openai import AsyncOpenAI

from app.llm.errors import (
    CONNECTION_TEST_LABELS,
    ConnectionTestCategory,
    LLMError,
    LLMErrorKind,
    classify_connection_failure,
    to_llm_error,
)
from app.llm.retry import Sleep, call_with_retry
from app.redact import get_known_api_keys, redact_text

logger = logging.getLogger("llm.client")

FIRST_CHUNK_TIMEOUT = 60.0  # 发送后等待首个片段（需求 3.8）
CHUNK_TIMEOUT = 30.0  # 流中相邻片段的最大间隔（需求 3.8）
TEST_CONNECTION_TIMEOUT = 15.0  # 测试连接（需求 2.7）

Messages = Sequence[dict[str, Any]]


class LLMConfigLike(Protocol):
    """配置提供者返回值；``app.settings.schema.DeepSeekSettings`` 满足该协议。"""

    api_key: str
    base_url: str
    model: str


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str
    model: str


ConfigProvider = Callable[[], LLMConfigLike]


@dataclass(frozen=True)
class ConnectionTestResult:
    """测试连接结果（需求 2.7、2.8）。成功时 ``category`` 为 None。"""

    ok: bool
    elapsed_ms: int
    category: ConnectionTestCategory | None = None
    message: str = ""  # 失败时为服务返回的错误信息（已脱敏）

    @property
    def label(self) -> str:
        """失败原因的中文类别；成功时为"连接成功"。"""
        return CONNECTION_TEST_LABELS[self.category] if self.category else "连接成功"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "category": self.category.value if self.category else None,
            "label": self.label,
            "message": self.message,
            "elapsed_ms": self.elapsed_ms,
        }


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


class LLMClient:
    """对话模型客户端。

    :param config_provider: 每次调用时读取当前配置的函数。
    :param sleep: 重试等待函数（默认 ``asyncio.sleep``），测试可注入虚拟时间。
    :param http_client: 可注入的 HTTP 客户端（测试用 ``MockTransport``）；省略时懒创建并由本对象关闭。
    """

    def __init__(
        self,
        config_provider: ConfigProvider,
        *,
        sleep: Sleep | None = None,
        http_client: Any | None = None,
    ) -> None:
        self._config_provider = config_provider
        self._sleep = sleep
        self._http = http_client
        self._owns_http = http_client is None

    # ------------------------------------------------------------------ 内部

    def _read_config(self) -> LLMConfig:
        cfg = self._config_provider()
        return LLMConfig(cfg.api_key or "", cfg.base_url or "", cfg.model or "")

    def _sdk_client(self, cfg: LLMConfig) -> AsyncOpenAI:
        if self._http is None:
            self._http = openai.DefaultAsyncHttpxClient()
        return AsyncOpenAI(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            max_retries=0,
            http_client=self._http,
        )

    @staticmethod
    def _keys(cfg: LLMConfig) -> list[str]:
        return [cfg.api_key] if cfg.api_key else []

    @staticmethod
    def _require_key(cfg: LLMConfig) -> None:
        if not cfg.api_key.strip():
            raise LLMError(LLMErrorKind.AUTH, "未配置 DeepSeek API Key")

    def _log_failure(self, call_type: str, cfg: LLMConfig, err: LLMError, started: float) -> None:
        keys = set(get_known_api_keys())
        keys.update(self._keys(cfg))
        logger.error(
            "外部模型调用失败 call_type=%s base_url=%s model=%s error_kind=%s error_code=%s message=%s elapsed_ms=%d",
            call_type,
            redact_text(cfg.base_url, keys),
            redact_text(cfg.model, keys),
            err.kind.value,
            redact_text(err.error_code or "-", keys),
            redact_text(err.message, keys),
            _elapsed_ms(started),
        )

    def _request_kwargs(
        self,
        cfg: LLMConfig,
        messages: Messages,
        *,
        temperature: float | None,
        max_tokens: int | None,
        json_mode: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": cfg.model, "messages": list(messages)}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if extra:
            kwargs.update(extra)
        return kwargs

    # ------------------------------------------------------------------ 非流式补全

    async def complete(
        self,
        messages: Messages,
        *,
        timeout: float,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        call_type: str = "complete",
        retry: bool = True,
    ) -> str:
        """非流式补全，返回回复文本。

        ``timeout`` 为**每次尝试**的超时秒数，由调用方（Router / Rewriter / 过滤分类 / 日报 / 评测）
        各自指定。限流与超时类错误按退避策略重试；失败抛出 :class:`LLMError`。
        ``retry=False`` 可关闭退避重试（调用方自行控制总时长时使用）。
        """
        cfg = self._read_config()
        started = time.monotonic()
        context = f"base_url={redact_text(cfg.base_url, self._keys(cfg))} model={cfg.model}"

        async def attempt() -> str:
            self._require_key(cfg)
            try:
                return await asyncio.wait_for(
                    self._complete_once(
                        cfg,
                        self._request_kwargs(
                            cfg, messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode
                        ),
                        timeout,
                    ),
                    timeout,
                )
            except TimeoutError as exc:
                raise LLMError(LLMErrorKind.TIMEOUT, f"请求超过 {timeout:g} 秒未完成") from exc

        try:
            if retry:
                return await call_with_retry(
                    attempt,
                    sleep=self._sleep,
                    call_type=call_type,
                    log_context=context,
                    known_keys=self._keys(cfg),
                )
            try:
                return await attempt()
            except Exception as exc:
                raise to_llm_error(exc, self._keys(cfg)) from exc
        except LLMError as err:
            self._log_failure(call_type, cfg, err, started)
            raise

    async def _complete_once(self, cfg: LLMConfig, kwargs: dict[str, Any], timeout: float) -> str:
        client = self._sdk_client(cfg)
        resp = await client.chat.completions.create(stream=False, timeout=timeout, **kwargs)
        if not resp.choices:
            raise LLMError(LLMErrorKind.OTHER, "模型服务返回了空的 choices")
        return resp.choices[0].message.content or ""

    # ------------------------------------------------------------------ 流式对话

    async def stream_chat(
        self,
        messages: Messages,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        first_chunk_timeout: float = FIRST_CHUNK_TIMEOUT,
        chunk_timeout: float = CHUNK_TIMEOUT,
        call_type: str = "chat",
    ) -> AsyncIterator[str]:
        """流式对话，逐段产出回复文本增量。

        - 发送后 ``first_chunk_timeout``（默认 60）秒未收到首个片段、或流中连续 ``chunk_timeout``
          （默认 30）秒无新片段，判定超时（需求 3.8）。
        - 在**产出第一段文本之前**发生的限流 / 超时错误按退避策略重试；一旦已向调用方产出内容，
          后续错误不再重试，直接以 :class:`LLMError` 抛出。
        - 调用方停止迭代（关闭生成器或取消任务）时会关闭底层流。
        """
        cfg = self._read_config()
        started = time.monotonic()
        context = f"base_url={redact_text(cfg.base_url, self._keys(cfg))} model={cfg.model}"
        kwargs = self._request_kwargs(cfg, messages, temperature=temperature, max_tokens=max_tokens)

        async def open_and_first() -> tuple[Any, Any, str | None]:
            """打开流并读取到第一段文本（或流结束）。返回 (stream, iterator, first_delta)。"""
            self._require_key(cfg)
            stream = None
            try:
                deadline = time.monotonic() + first_chunk_timeout
                client = self._sdk_client(cfg)
                stream = await self._within(
                    client.chat.completions.create(stream=True, timeout=first_chunk_timeout, **kwargs),
                    deadline,
                    f"发送后 {first_chunk_timeout:g} 秒内未收到首个回复片段",
                )
                iterator = stream.__aiter__()
                wait_msg = f"发送后 {first_chunk_timeout:g} 秒内未收到首个回复片段"
                while True:
                    try:
                        chunk = await self._within(iterator.__anext__(), deadline, wait_msg)
                    except StopAsyncIteration:
                        return stream, iterator, None
                    delta = self._delta_text(chunk)
                    if delta:
                        return stream, iterator, delta
                    # 没有文本的片段（如仅含 role）：之后相邻片段间隔按 chunk_timeout 计
                    deadline = time.monotonic() + chunk_timeout
                    wait_msg = f"流中连续 {chunk_timeout:g} 秒无新片段"
            except BaseException:
                await self._close_stream(stream)
                raise

        try:
            stream, iterator, first = await call_with_retry(
                open_and_first,
                sleep=self._sleep,
                call_type=call_type,
                log_context=context,
                known_keys=self._keys(cfg),
            )
        except LLMError as err:
            self._log_failure(call_type, cfg, err, started)
            raise

        try:
            if first is not None:
                yield first
                while True:
                    try:
                        chunk = await self._within(
                            iterator.__anext__(),
                            time.monotonic() + chunk_timeout,
                            f"流中连续 {chunk_timeout:g} 秒无新片段",
                        )
                    except StopAsyncIteration:
                        break
                    except Exception as exc:
                        err = to_llm_error(exc, self._keys(cfg))
                        self._log_failure(call_type, cfg, err, started)
                        if err is exc:
                            raise
                        raise err from exc
                    delta = self._delta_text(chunk)
                    if delta:
                        yield delta
        finally:
            await self._close_stream(stream)

    @staticmethod
    def _delta_text(chunk: Any) -> str:
        choices = getattr(chunk, "choices", None)
        if not choices:
            return ""
        delta = getattr(choices[0], "delta", None)
        return (getattr(delta, "content", None) or "") if delta is not None else ""

    @staticmethod
    async def _within(awaitable: Awaitable[Any], deadline: float, timeout_message: str) -> Any:
        """在截止时间前等待 ``awaitable``，超时抛出 timeout 类 :class:`LLMError`。"""
        remaining = max(deadline - time.monotonic(), 0.0)
        try:
            return await asyncio.wait_for(awaitable, remaining)
        except TimeoutError as exc:
            raise LLMError(LLMErrorKind.TIMEOUT, timeout_message) from exc

    @staticmethod
    async def _close_stream(stream: Any) -> None:
        if stream is None:
            return
        try:
            await stream.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ 测试连接

    async def test_connection(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = TEST_CONNECTION_TIMEOUT,
    ) -> ConnectionTestResult:
        """向服务发送一次最小请求，``timeout``（默认 15）秒内返回成功或归类后的失败（需求 2.7、2.8）。

        显式传入的参数优先（用于"设置页当前输入的配置"），未传入的项取自配置提供者。
        测试请求不做退避重试。该方法不抛出业务异常，失败以 ``ok=False`` 的结果返回。
        """
        base = self._read_config()
        cfg = LLMConfig(
            base.api_key if api_key is None else api_key,
            base.base_url if base_url is None else base_url,
            base.model if model is None else model,
        )
        started = time.monotonic()
        try:
            self._require_key(cfg)
            client = self._sdk_client(cfg)
            await asyncio.wait_for(
                client.chat.completions.create(
                    model=cfg.model,
                    messages=[{"role": "user", "content": "ping"}],
                    max_tokens=1,
                    stream=False,
                    timeout=timeout,
                ),
                timeout,
            )
        except TimeoutError:
            err = LLMError(LLMErrorKind.TIMEOUT, f"{timeout:g} 秒内未得到响应")
        except Exception as exc:
            err = to_llm_error(exc, self._keys(cfg))
        else:
            return ConnectionTestResult(ok=True, elapsed_ms=_elapsed_ms(started))
        self._log_failure("test_connection", cfg, err, started)
        return ConnectionTestResult(
            ok=False,
            elapsed_ms=_elapsed_ms(started),
            category=classify_connection_failure(err),
            message=err.message,
        )

    # ------------------------------------------------------------------ 生命周期

    async def aclose(self) -> None:
        """关闭由本对象创建的 HTTP 客户端（注入的客户端由注入方管理）。"""
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None
