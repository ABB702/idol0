"""属性 30：抓取礼貌性。

**Validates: Requirements 12.5, 14.10**

使用虚拟时间：注入的 clock 与 sleep 共享同一个假时间，sleep 不真正睡眠，
而是登记唤醒时刻；当所有任务都被阻塞时，驱动器把假时钟推进到最早的唤醒时刻。
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import math
from collections import defaultdict
from collections.abc import Coroutine
from typing import Any

import httpx
from hypothesis import given, settings
from hypothesis import strategies as st

from app.crawl.adapters.base import FetchErrorKind
from app.crawl.crawler import Crawler
from app.crawl.rate_limit import HostRateLimiter
from app.crawl.robots import RobotsCache

EPS = 1e-9


class VirtualTime:
    """共享的假时钟 + 假 sleep + 推进时间的驱动器。"""

    def __init__(self) -> None:
        self.now = 0.0
        self._heap: list[tuple[float, int, asyncio.Future[None]]] = []
        self._seq = itertools.count()

    def clock(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        heapq.heappush(self._heap, (self.now + max(0.0, delay), next(self._seq), fut))
        await fut

    async def run(self, coro: Coroutine[Any, Any, Any], settle: int = 60) -> Any:
        task = asyncio.ensure_future(coro)
        idle_rounds = 0
        while not task.done():
            for _ in range(settle):
                await asyncio.sleep(0)
                if task.done():
                    break
            if task.done():
                break
            if self._heap:
                idle_rounds = 0
                wake, _, fut = heapq.heappop(self._heap)
                self.now = max(self.now, wake)
                if not fut.done():
                    fut.set_result(None)
            else:
                idle_rounds += 1
                assert idle_rounds < 200, "任务既未完成也没有等待中的 sleep（疑似死锁）"
        return task.result()


def spec_interval(delay: float | None) -> float:
    """规格：max(1.0, Crawl-delay)；None / NaN / 负数按未设置处理。"""
    if delay is None or math.isnan(delay) or delay < 0:
        return 1.0
    return max(1.0, delay)


# ---------------------------------------------------------------------------
# 限速器
# ---------------------------------------------------------------------------

HOSTS = ["a.example.com", "b.example.com", "c.example.org", "d.example.net"]
DELAYS = [None, 0, 0.5, 1, 2.5, 100, float("nan"), -1, -0.5]
OFFSETS = [0, 0, 0, 0.5, 1, 3]


def _case(host: str, mode: int) -> str:
    return (host, host.upper(), host.title())[mode]


limiter_requests = st.lists(
    st.tuples(
        st.integers(0, len(HOSTS) - 1),
        st.integers(0, 2),
        st.sampled_from(DELAYS),
        st.sampled_from(OFFSETS),
    ),
    min_size=1,
    max_size=15,
)


async def _run_limiter(
    vt: VirtualTime, requests: list[tuple[str, float | None, float]]
) -> list[tuple[float, float]]:
    """并发发出所有请求，返回每个请求的 (到达时刻, 发起时刻)。"""
    limiter = HostRateLimiter(clock=vt.clock, sleep=vt.sleep)
    result: list[tuple[float, float]] = [(0.0, 0.0)] * len(requests)

    async def one(i: int, host: str, delay: float | None, offset: float) -> None:
        if offset > 0:
            await vt.sleep(offset)
        arrival = vt.now
        await limiter.acquire(host, delay)
        result[i] = (arrival, vt.now)

    await asyncio.gather(*(one(i, h, d, o) for i, (h, d, o) in enumerate(requests)))
    return result


# Feature: knowledge-agent-app, Property 30: 抓取礼貌性
@settings(max_examples=150, deadline=None)
@given(raw=limiter_requests)
def test_p30_rate_limiter_spacing_and_isolation(raw: list[tuple[int, int, Any, float]]) -> None:
    requests = [(_case(HOSTS[h], m), d, o) for h, m, d, o in raw]
    keys = [HOSTS[h] for h, _, _, _ in raw]  # 大小写无关的规范主机名

    vt = VirtualTime()
    times = asyncio.run(vt.run(_run_limiter(vt, requests)))

    by_host: dict[str, list[int]] = defaultdict(list)
    for i, key in enumerate(keys):
        by_host[key].append(i)

    for key, idxs in by_host.items():
        ordered = sorted(idxs, key=lambda i: (times[i][1], i))
        # 第一次请求不等待：发起时刻 == 到达时刻（按发起顺序最早的那个请求）
        first = ordered[0]
        assert times[first][1] == times[first][0]
        # 相邻两次请求发起间隔 ≥ max(1.0, 后一个请求的 Crawl-delay)
        for prev, nxt in zip(ordered, ordered[1:], strict=False):
            gap = times[nxt][1] - times[prev][1]
            need = spec_interval(requests[nxt][1])
            assert gap >= need - EPS, (key, gap, need)
        # 不早于到达时刻
        for i in idxs:
            assert times[i][1] >= times[i][0]

        # 主机互不影响：只含该主机请求的单独运行，发起时刻序列必须完全一致
        solo_vt = VirtualTime()
        solo_reqs = [requests[i] for i in idxs]
        solo = asyncio.run(solo_vt.run(_run_limiter(solo_vt, solo_reqs)))
        combined_starts = sorted(times[i][1] for i in idxs)
        solo_starts = sorted(s for _, s in solo)
        assert len(combined_starts) == len(solo_starts)
        for a, b in zip(combined_starts, solo_starts, strict=True):
            assert abs(a - b) <= EPS, (key, combined_starts, solo_starts)


# ---------------------------------------------------------------------------
# Crawler + robots
# ---------------------------------------------------------------------------

CRAWL_HOSTS = ["x.example.com", "y.example.org", "z.example.net"]
MODES = ["rules", "4xx", "5xx", "neterr"]
ROBOTS_DELAYS = [None, 0, 1, 3, 100]  # Python robotparser 仅支持整数 Crawl-delay


class _Site:
    def __init__(self, mode: str, status: int, delay: int | None) -> None:
        self.mode = mode
        self.status = status
        self.delay = delay

    def allows(self, path: str) -> bool:
        if self.mode == "rules":
            return not path.startswith("/private/")
        return self.mode == "4xx"

    def min_gap(self) -> float:
        return spec_interval(self.delay) if self.mode == "rules" else 1.0


site_strategy = st.builds(
    _Site,
    st.sampled_from(MODES),
    st.integers(0, 11),  # 状态码选择器：4xx 取 (401,403,404,410)，5xx 取 (500,503)
    st.sampled_from(ROBOTS_DELAYS),
)

crawl_url_strategy = st.tuples(
    st.integers(0, len(CRAWL_HOSTS) - 1),
    st.integers(0, 1),  # 主机名大小写
    st.booleans(),  # 是否位于 /private/ 下
)


class _SpyLimiter(HostRateLimiter):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.acquired: list[str] = []

    async def acquire(self, host: str, crawl_delay: float | None = None) -> None:
        self.acquired.append(host.strip().lower())
        await super().acquire(host, crawl_delay)


# Feature: knowledge-agent-app, Property 30: 抓取礼貌性
@settings(max_examples=100, deadline=None)
@given(
    sites=st.lists(site_strategy, min_size=len(CRAWL_HOSTS), max_size=len(CRAWL_HOSTS)),
    urls=st.lists(crawl_url_strategy, min_size=1, max_size=12),
)
def test_p30_crawler_respects_robots_and_spacing(
    sites: list[_Site], urls: list[tuple[int, int, bool]]
) -> None:
    site_by_host = dict(zip(CRAWL_HOSTS, sites, strict=True))
    vt = VirtualTime()
    page_times: dict[str, list[float]] = defaultdict(list)
    page_paths: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        site = site_by_host[host]
        if request.url.path == "/robots.txt":
            if site.mode == "neterr":
                raise httpx.ConnectError("boom", request=request)
            if site.mode == "4xx":
                return httpx.Response((401, 403, 404, 410)[site.status % 4])
            if site.mode == "5xx":
                return httpx.Response((500, 503)[site.status % 2])
            lines = ["User-agent: *"]
            if site.delay is not None:
                lines.append(f"Crawl-delay: {site.delay}")
            lines.append("Disallow: /private/")
            return httpx.Response(200, text="\n".join(lines) + "\n")
        page_times[host].append(vt.now)
        page_paths.append((host, request.url.path))
        return httpx.Response(
            200, headers={"content-type": "text/html; charset=utf-8"}, text="<html></html>"
        )

    targets: list[tuple[str, str, str]] = []  # (规范主机, 路径, URL)
    for n, (h, upper, private) in enumerate(urls):
        host = CRAWL_HOSTS[h]
        shown = host.upper() if upper else host
        path = f"/{'private' if private else 'public'}/{n}"
        targets.append((host, path, f"https://{shown}{path}"))

    async def scenario() -> tuple[list[Any], _SpyLimiter]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            limiter = _SpyLimiter(clock=vt.clock, sleep=vt.sleep)
            crawler = Crawler(client, robots=RobotsCache(client), limiter=limiter)
            outcomes = await asyncio.gather(*(crawler.fetch_outcome(u) for _, _, u in targets))
            return list(outcomes), limiter

    outcomes, limiter = asyncio.run(vt.run(scenario(), settle=300))

    expected_allowed = [site_by_host[h].allows(p) for h, p, _ in targets]

    # 被禁止的 URL 绝不发出页面请求；允许的 URL 恰好发出一次
    sent = defaultdict(int)
    for host, path in page_paths:
        sent[(host, path)] += 1
    for (host, path, _), allowed, outcome in zip(targets, expected_allowed, outcomes, strict=True):
        if allowed:
            assert outcome.ok, (host, path, outcome.error)
            assert sent[(host, path)] == 1
        else:
            assert sent[(host, path)] == 0
            assert outcome.error is not None
            assert outcome.error.kind is FetchErrorKind.ROBOTS_DENIED

    # 被 robots 禁止的 URL 不触发限速器 acquire
    allowed_per_host: dict[str, int] = defaultdict(int)
    for (host, _, _), allowed in zip(targets, expected_allowed, strict=True):
        if allowed:
            allowed_per_host[host] += 1
    acquired_per_host: dict[str, int] = defaultdict(int)
    for host in limiter.acquired:
        acquired_per_host[host] += 1
    assert dict(acquired_per_host) == dict(allowed_per_host)

    # 同一主机相邻两次页面请求间隔 ≥ max(1.0, Crawl-delay)
    for host, ts in page_times.items():
        need = site_by_host[host].min_gap()
        ts_sorted = sorted(ts)
        for a, b in zip(ts_sorted, ts_sorted[1:], strict=False):
            assert b - a >= need - EPS, (host, b - a, need)
