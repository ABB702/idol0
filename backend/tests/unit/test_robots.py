"""RobotsCache 单元测试（httpx.MockTransport，无真实网络）。"""

from __future__ import annotations

import httpx

from app.crawl.robots import USER_AGENT, RobotsCache


class Recorder:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.handler(request)


def make_cache(handler, clock=None, **kw) -> tuple[RobotsCache, Recorder, httpx.AsyncClient]:
    rec = Recorder(handler)
    client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    cache = RobotsCache(client, clock=clock or (lambda: 0.0), **kw)
    return cache, rec, client


ROBOTS = """\
User-agent: *
Disallow: /private/
Crawl-delay: 3

User-agent: idol0-bot
Disallow: /secret/
Crawl-delay: 7
"""


async def test_allow_disallow_and_crawl_delay() -> None:
    cache, rec, client = make_cache(lambda r: httpx.Response(200, text=ROBOTS))
    async with client:
        assert await cache.allowed("https://a.com/docs/x")
        assert not await cache.allowed("https://a.com/secret/x")
        # 命中 idol0-bot 专属分组，而非 * 分组
        assert await cache.allowed("https://a.com/private/x")
        assert cache.crawl_delay("a.com") == 7.0
    assert len(rec.requests) == 1
    assert rec.requests[0].url == "https://a.com/robots.txt"
    assert rec.requests[0].headers["user-agent"] == USER_AGENT


async def test_crawl_delay_unknown_host_is_none() -> None:
    cache, _, client = make_cache(lambda r: httpx.Response(200, text="User-agent: *\nDisallow:\n"))
    async with client:
        assert cache.crawl_delay("never.com") is None
        assert await cache.allowed("https://a.com/x")
        assert cache.crawl_delay("a.com") is None


async def test_4xx_means_allow_all() -> None:
    for status in (401, 403, 404, 410):
        cache, _, client = make_cache(lambda r, s=status: httpx.Response(s))
        async with client:
            assert await cache.allowed("https://a.com/anything"), status
            assert cache.crawl_delay("a.com") is None


async def test_5xx_means_disallow_all() -> None:
    cache, _, client = make_cache(lambda r: httpx.Response(503))
    async with client:
        assert not await cache.allowed("https://a.com/anything")


async def test_network_error_and_timeout_mean_disallow_all() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    cache, _, client = make_cache(boom)
    async with client:
        assert not await cache.allowed("https://a.com/x")

    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    cache, _, client = make_cache(slow)
    async with client:
        assert not await cache.allowed("https://a.com/x")


async def test_invalid_urls_are_not_allowed_and_make_no_request() -> None:
    cache, rec, client = make_cache(lambda r: httpx.Response(200, text=""))
    async with client:
        assert not await cache.allowed("ftp://a.com/x")
        assert not await cache.allowed("not a url")
        assert not await cache.allowed("https:///x")
    assert rec.requests == []


async def test_cache_per_host_and_ttl_refresh() -> None:
    now = [0.0]
    cache, rec, client = make_cache(
        lambda r: httpx.Response(200, text="User-agent: *\nDisallow: /x\n"),
        clock=lambda: now[0],
        ttl=100.0,
    )
    async with client:
        await cache.allowed("https://a.com/1")
        await cache.allowed("https://a.com/2")
        await cache.allowed("https://b.com/1")
        assert len(rec.requests) == 2  # 每个主机一次
        now[0] = 99.0
        await cache.allowed("https://a.com/3")
        assert len(rec.requests) == 2
        now[0] = 101.0
        await cache.allowed("https://a.com/4")
        assert len(rec.requests) == 3  # 过期后重新获取


async def test_failure_uses_short_ttl_then_recovers() -> None:
    now = [0.0]
    state = {"status": 500}

    def handler(request: httpx.Request) -> httpx.Response:
        if state["status"] == 500:
            return httpx.Response(500)
        return httpx.Response(200, text="User-agent: *\nDisallow:\n")

    cache, _, client = make_cache(handler, clock=lambda: now[0], error_ttl=60.0)
    async with client:
        assert not await cache.allowed("https://a.com/x")
        state["status"] = 200
        now[0] = 30.0
        assert not await cache.allowed("https://a.com/x")  # 仍在失败缓存内
        now[0] = 61.0
        assert await cache.allowed("https://a.com/x")


async def test_robots_request_uses_30s_timeout() -> None:
    cache, rec, client = make_cache(lambda r: httpx.Response(200, text=""))
    async with client:
        await cache.allowed("https://a.com/x")
    assert rec.requests[0].extensions["timeout"]["read"] == 30.0
