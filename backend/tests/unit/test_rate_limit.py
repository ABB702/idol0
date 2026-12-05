"""HostRateLimiter 单元测试（虚拟时间）。"""

from __future__ import annotations

import asyncio

from app.crawl.rate_limit import HostRateLimiter, effective_interval


class FakeTime:
    def __init__(self) -> None:
        self.now = 100.0

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_effective_interval_floor_and_invalid() -> None:
    assert effective_interval(None) == 1.0
    assert effective_interval(0.2) == 1.0
    assert effective_interval(3.5) == 3.5
    assert effective_interval(-1) == 1.0
    assert effective_interval(float("nan")) == 1.0
    assert effective_interval(float("inf")) == 1.0


async def test_same_host_spaced_at_least_one_second() -> None:
    ft = FakeTime()
    limiter = HostRateLimiter(clock=ft.clock, sleep=ft.sleep)
    starts: list[float] = []
    for _ in range(4):
        await limiter.acquire("example.com")
        starts.append(ft.clock())
    assert all(b - a >= 1.0 for a, b in zip(starts, starts[1:]))


async def test_crawl_delay_larger_than_one_second_is_respected() -> None:
    ft = FakeTime()
    limiter = HostRateLimiter(clock=ft.clock, sleep=ft.sleep)
    starts: list[float] = []
    for _ in range(3):
        await limiter.acquire("example.com", 5.0)
        starts.append(ft.clock())
    assert starts[1] - starts[0] >= 5.0
    assert starts[2] - starts[1] >= 5.0


async def test_first_request_and_other_hosts_do_not_wait() -> None:
    ft = FakeTime()
    limiter = HostRateLimiter(clock=ft.clock, sleep=ft.sleep)
    t0 = ft.clock()
    await limiter.acquire("a.com")
    await limiter.acquire("b.com")
    assert ft.clock() == t0


async def test_no_sleep_when_enough_time_elapsed() -> None:
    ft = FakeTime()
    limiter = HostRateLimiter(clock=ft.clock, sleep=ft.sleep)
    await limiter.acquire("a.com")
    ft.now += 10
    t = ft.clock()
    await limiter.acquire("a.com")
    assert ft.clock() == t


async def test_concurrent_requests_same_host_are_serialized() -> None:
    ft = FakeTime()
    limiter = HostRateLimiter(clock=ft.clock, sleep=ft.sleep)
    starts: list[float] = []

    async def worker() -> None:
        await limiter.acquire("Example.com")
        starts.append(ft.clock())

    await asyncio.gather(*(worker() for _ in range(5)))
    starts.sort()
    assert all(b - a >= 1.0 for a, b in zip(starts, starts[1:]))
