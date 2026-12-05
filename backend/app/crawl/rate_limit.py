"""按主机的抓取限速（需求 12.5、14.10）。

同一主机相邻两次请求的发起间隔不少于 ``max(1.0, Crawl-delay)`` 秒；不同主机互不影响。
时钟与睡眠函数可注入，便于在虚拟时间下做属性测试。
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable

# 相邻两次请求发起间隔的下限（秒）
MIN_INTERVAL_SECONDS = 1.0


def effective_interval(crawl_delay: float | None) -> float:
    """返回 ``max(1.0, Crawl-delay)``；非法的 Crawl-delay（None、负数、NaN、无穷）按未设置处理。"""
    if crawl_delay is None or not math.isfinite(crawl_delay) or crawl_delay < 0:
        return MIN_INTERVAL_SECONDS
    return max(MIN_INTERVAL_SECONDS, float(crawl_delay))


class HostRateLimiter:
    """每个主机一把 ``asyncio.Lock`` 加最近一次发起时间。

    调用方在发起每个网络请求之前 ``await limiter.acquire(host, crawl_delay)``；
    该协程返回的时刻即视为该请求的"发起时刻"。
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._clock = clock
        self._sleep = sleep
        self._locks: dict[str, asyncio.Lock] = {}
        self._last_start: dict[str, float] = {}

    @staticmethod
    def _key(host: str) -> str:
        return host.strip().lower()

    async def acquire(self, host: str, crawl_delay: float | None = None) -> None:
        """等待到该主机允许发起下一次请求为止，并记录本次发起时间。"""
        key = self._key(host)
        lock = self._locks.setdefault(key, asyncio.Lock())
        interval = effective_interval(crawl_delay)
        async with lock:
            last = self._last_start.get(key)
            if last is not None:
                # 循环复核：真实睡眠可能略早于目标时刻返回
                while True:
                    remaining = last + interval - self._clock()
                    if remaining <= 0:
                        break
                    await self._sleep(remaining)
            self._last_start[key] = self._clock()
