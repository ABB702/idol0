"""外部模型调用的指数退避重试（需求 20.4–20.6）。

规则：
- 仅对限流与超时类错误、且**尚未向调用方推送任何回复片段**时重试；
- 等待 1、2、4 秒，最多重试 3 次（共最多 4 次尝试），每次重试写一条含序号的 WARN 日志；
- 鉴权失败、余额不足、请求参数错误及其他错误不重试，立即抛出；
- 3 次重试后仍失败时抛出最后一次错误；成功后不再重试。

等待函数可注入，便于测试使用虚拟时间。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import TypeVar

from app.llm.errors import LLMError, to_llm_error

logger = logging.getLogger("llm.retry")

T = TypeVar("T")

RETRY_DELAYS: tuple[float, ...] = (1.0, 2.0, 4.0)
MAX_RETRIES = len(RETRY_DELAYS)

Sleep = Callable[[float], Awaitable[None]]


def retry_delay(
    err: LLMError,
    retries_done: int,
    emitted: bool = False,
    delays: Sequence[float] = RETRY_DELAYS,
) -> float | None:
    """纯函数：下一次重试前应等待的秒数；不应重试时返回 None。"""
    if emitted or not err.retryable or retries_done >= len(delays):
        return None
    return delays[retries_done]


async def call_with_retry(
    op: Callable[[], Awaitable[T]],
    *,
    sleep: Sleep | None = None,
    emitted: Callable[[], bool] | None = None,
    delays: Sequence[float] = RETRY_DELAYS,
    call_type: str = "llm",
    log_context: str = "",
    known_keys: Sequence[str] | None = None,
) -> T:
    """执行 ``op``，按重试策略处理失败。

    - ``op``：每次尝试调用一次的无参协程函数；抛出的异常经 :func:`to_llm_error` 归类。
    - ``sleep``：等待函数，默认 ``asyncio.sleep``（调用时才解析，便于替换）。
    - ``emitted``：返回"是否已向调用方推送过回复片段"，为 True 时不再重试。
    - 失败时抛出 :class:`LLMError`（鉴权 / 余额 / 参数错误立即抛出；重试耗尽则抛最后一次错误），
      其 ``attempts`` 为实际尝试次数。``asyncio.CancelledError`` 原样传播。
    """
    do_sleep = sleep if sleep is not None else asyncio.sleep
    retries_done = 0
    while True:
        try:
            return await op()
        except Exception as exc:
            err = to_llm_error(exc, known_keys)
            err.attempts = retries_done + 1
            delay = retry_delay(err, retries_done, emitted() if emitted else False, delays)
            if delay is None:
                if err is exc:
                    raise
                raise err from exc
            retries_done += 1
            logger.warning(
                "%s 调用失败（%s：%s），%s 秒后进行第 %d/%d 次重试%s",
                call_type,
                err.kind.value,
                err.message,
                f"{delay:g}",
                retries_done,
                len(delays),
                f"（{log_context}）" if log_context else "",
            )
            await do_sleep(delay)
