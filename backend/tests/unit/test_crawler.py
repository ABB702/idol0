"""Crawler 与站点适配器协议单元测试（httpx.MockTransport，无真实网络）。"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from app.crawl.adapters.base import (
    AdapterBase,
    Candidate,
    CrawlMode,
    FetchError,
    FetchErrorKind,
    SourceAdapter,
)
from app.crawl.adapters.docs import DocsSiteAdapter, extract_links
from app.crawl.crawler import (
    ACCEPT_LANGUAGE,
    MAX_BODY_BYTES,
    MAX_REDIRECTS,
    REQUEST_TIMEOUT_SECONDS,
    Crawler,
)
from app.crawl.rate_limit import HostRateLimiter
from app.crawl.robots import USER_AGENT, RobotsCache

HTML = {"content-type": "text/html; charset=utf-8"}
ROBOTS_TXT = "User-agent: *\nDisallow: /private/\nCrawl-delay: 4\n"


class Env:
    """组装 Crawler：记录页面请求（不含 robots.txt）以及 robots / 限速 / 请求的先后顺序。"""

    def __init__(self, handler, *, robots_txt: str = ROBOTS_TXT, **kw) -> None:
        self.page_requests: list[httpx.Request] = []
        self.events: list[tuple] = []
        self.acquires: list[tuple[str, float | None]] = []

        def transport(request: httpx.Request):
            if request.url.path == "/robots.txt":
                return httpx.Response(200, text=robots_txt)
            self.page_requests.append(request)
            self.events.append(("request", str(request.url)))
            return handler(request)

        self.client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
        robots = RobotsCache(self.client, clock=lambda: 0.0)
        env = self

        class _Robots(RobotsCache):
            async def allowed(self, url: str) -> bool:
                env.events.append(("robots", url))
                return await robots.allowed(url)

            def crawl_delay(self, host: str):
                return robots.crawl_delay(host)

        class _Limiter(HostRateLimiter):
            async def acquire(self, host: str, crawl_delay: float | None = None) -> None:
                env.events.append(("acquire", host))
                env.acquires.append((host, crawl_delay))

        self.crawler = Crawler(
            self.client,
            robots=_Robots(self.client),
            limiter=_Limiter(),
            **kw,
        )


def ok_page(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, headers=HTML, content=b"<html>hi</html>")


async def test_success_returns_bytes_headers_and_final_url() -> None:
    env = Env(ok_page)
    async with env.client:
        page = await env.crawler.fetch("https://a.com/docs/x")
    assert page.content == b"<html>hi</html>"
    assert page.status_code == 200
    assert page.url == page.final_url == "https://a.com/docs/x"
    assert page.headers["content-type"] == HTML["content-type"]


async def test_check_order_robots_then_limiter_then_request() -> None:
    env = Env(ok_page)
    async with env.client:
        await env.crawler.fetch("https://a.com/docs/x")
    assert [e[0] for e in env.events] == ["robots", "acquire", "request"]
    # 限速器拿到的是 robots 的 Crawl-delay（网络位置含主机）
    assert env.acquires == [("a.com", 4.0)]


async def test_user_agent_and_language_headers() -> None:
    env = Env(ok_page)
    async with env.client:
        await env.crawler.fetch("https://a.com/docs/x")
    req = env.page_requests[0]
    assert req.headers["user-agent"] == USER_AGENT == "idol0-bot/1.0"
    assert req.headers["accept-language"] == ACCEPT_LANGUAGE == "zh-CN,zh;q=0.9,en;q=0.8"


@pytest.mark.parametrize("mode", list(CrawlMode))
async def test_robots_denied_sends_no_request(mode: CrawlMode) -> None:
    env = Env(ok_page)
    async with env.client:
        with pytest.raises(FetchError) as ei:
            await env.crawler.fetch("https://a.com/private/secret")
    err = ei.value
    assert err.kind is FetchErrorKind.ROBOTS_DENIED
    assert env.page_requests == []
    assert env.acquires == []
    expected = "robots 禁止" if mode is CrawlMode.INITIAL_BUILD else "抓取失败"
    assert err.discard_category(mode) == expected


@pytest.mark.parametrize("kind", [k for k in FetchErrorKind if k is not FetchErrorKind.ROBOTS_DENIED])
def test_other_errors_always_count_as_fetch_failed(kind: FetchErrorKind) -> None:
    err = FetchError(kind, "https://a.com/")
    for mode in CrawlMode:
        assert err.discard_category(mode) == "抓取失败"


@pytest.mark.parametrize(
    "url",
    ["ftp://a.com/x", "not a url", "", "javascript:alert(1)", "https://a.com/" + "x" * 2100],
)
async def test_invalid_url_sends_no_request(url: str) -> None:
    env = Env(ok_page)
    async with env.client:
        with pytest.raises(FetchError) as ei:
            await env.crawler.fetch(url)
    assert ei.value.kind is FetchErrorKind.INVALID_URL
    assert ei.value.reason.startswith("URL 不合法")
    assert env.events == []
    for mode in CrawlMode:
        assert ei.value.discard_category(mode) == "抓取失败"


def test_default_timeout_is_30_seconds() -> None:
    assert REQUEST_TIMEOUT_SECONDS == 30.0
    assert MAX_REDIRECTS == 5
    assert MAX_BODY_BYTES == 5 * 1024 * 1024


async def test_total_timeout_applies_to_slow_response() -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return ok_page(request)

    env = Env(slow, timeout=0.05)
    async with env.client:
        with pytest.raises(FetchError) as ei:
            await env.crawler.fetch("https://a.com/x")
    assert ei.value.kind is FetchErrorKind.TIMEOUT


async def test_httpx_timeout_maps_to_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    env = Env(handler)
    async with env.client:
        with pytest.raises(FetchError) as ei:
            await env.crawler.fetch("https://a.com/x")
    assert ei.value.kind is FetchErrorKind.TIMEOUT


async def test_network_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    env = Env(handler)
    async with env.client:
        with pytest.raises(FetchError) as ei:
            await env.crawler.fetch("https://a.com/x")
    assert ei.value.kind is FetchErrorKind.NETWORK_ERROR


@pytest.mark.parametrize("status", [400, 403, 404, 429, 500, 503])
async def test_http_error_status(status: int) -> None:
    env = Env(lambda r: httpx.Response(status, headers=HTML, content=b"err"))
    async with env.client:
        with pytest.raises(FetchError) as ei:
            await env.crawler.fetch("https://a.com/x")
    assert ei.value.kind is FetchErrorKind.HTTP_STATUS
    assert ei.value.status_code == status
    assert str(status) in ei.value.reason


@pytest.mark.parametrize(
    "headers",
    [{"content-type": "application/json"}, {"content-type": "application/pdf"}, {}],
)
async def test_non_html_content_type_rejected(headers: dict[str, str]) -> None:
    env = Env(lambda r: httpx.Response(200, headers=headers, content=b"{}"))
    async with env.client:
        with pytest.raises(FetchError) as ei:
            await env.crawler.fetch("https://a.com/x")
    assert ei.value.kind is FetchErrorKind.UNSUPPORTED_CONTENT_TYPE


async def test_xhtml_content_type_accepted() -> None:
    env = Env(
        lambda r: httpx.Response(
            200, headers={"content-type": "Application/XHTML+xml; charset=utf-8"}, content=b"<html/>"
        )
    )
    async with env.client:
        page = await env.crawler.fetch("https://a.com/x")
    assert page.content == b"<html/>"


async def test_oversized_body_by_content_length() -> None:
    env = Env(lambda r: httpx.Response(200, headers=HTML, content=b"x" * 100), max_body_bytes=50)
    async with env.client:
        with pytest.raises(FetchError) as ei:
            await env.crawler.fetch("https://a.com/x")
    assert ei.value.kind is FetchErrorKind.TOO_LARGE


async def test_oversized_body_while_streaming_without_content_length() -> None:
    async def body():
        for _ in range(10):
            yield b"x" * 10

    env = Env(lambda r: httpx.Response(200, headers=HTML, content=body()), max_body_bytes=50)
    async with env.client:
        with pytest.raises(FetchError) as ei:
            await env.crawler.fetch("https://a.com/x")
    assert ei.value.kind is FetchErrorKind.TOO_LARGE


async def test_body_exactly_at_limit_is_accepted() -> None:
    env = Env(lambda r: httpx.Response(200, headers=HTML, content=b"x" * 50), max_body_bytes=50)
    async with env.client:
        page = await env.crawler.fetch("https://a.com/x")
    assert len(page.content) == 50


async def test_redirect_followed_and_each_hop_checked_and_rate_limited() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "/new"})
        if request.url.path == "/new":
            return httpx.Response(302, headers={"location": "https://b.com/final"})
        return ok_page(request)

    env = Env(handler)
    async with env.client:
        page = await env.crawler.fetch("https://a.com/old")
    assert page.url == "https://a.com/old"
    assert page.final_url == "https://b.com/final"
    assert [e[0] for e in env.events] == ["robots", "acquire", "request"] * 3
    assert [h for h, _ in env.acquires] == ["a.com", "a.com", "b.com"]


async def test_redirect_to_robots_denied_target_sends_no_request_for_it() -> None:
    env = Env(lambda r: httpx.Response(302, headers={"location": "/private/x"}))
    async with env.client:
        with pytest.raises(FetchError) as ei:
            await env.crawler.fetch("https://a.com/start")
    assert ei.value.kind is FetchErrorKind.ROBOTS_DENIED
    assert ei.value.url == "https://a.com/private/x"
    assert [str(r.url) for r in env.page_requests] == ["https://a.com/start"]


async def test_redirect_to_invalid_scheme() -> None:
    env = Env(lambda r: httpx.Response(302, headers={"location": "ftp://a.com/x"}))
    async with env.client:
        with pytest.raises(FetchError) as ei:
            await env.crawler.fetch("https://a.com/start")
    assert ei.value.kind is FetchErrorKind.INVALID_URL


async def test_too_many_redirects() -> None:
    env = Env(lambda r: httpx.Response(302, headers={"location": "/loop"}))
    async with env.client:
        with pytest.raises(FetchError) as ei:
            await env.crawler.fetch("https://a.com/loop")
    assert ei.value.kind is FetchErrorKind.TOO_MANY_REDIRECTS
    # 初始请求 + 5 次重定向
    assert len(env.page_requests) == MAX_REDIRECTS + 1


async def test_exactly_five_redirects_is_allowed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        n = int(request.url.path.lstrip("/") or 0)
        if n < 5:
            return httpx.Response(302, headers={"location": f"/{n + 1}"})
        return ok_page(request)

    env = Env(handler)
    async with env.client:
        page = await env.crawler.fetch("https://a.com/0")
    assert page.final_url == "https://a.com/5"


async def test_rate_limiter_enforces_interval_with_fake_clock() -> None:
    """真实 HostRateLimiter + 假时钟：同主机两次抓取间隔取 robots 的 Crawl-delay。"""
    now = [0.0]
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    def transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=ROBOTS_TXT)
        return ok_page(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        crawler = Crawler(
            client,
            robots=RobotsCache(client, clock=lambda: now[0]),
            limiter=HostRateLimiter(clock=lambda: now[0], sleep=fake_sleep),
        )
        await crawler.fetch("https://a.com/1")
        await crawler.fetch("https://a.com/2")
    assert sleeps == [4.0]


async def test_fetch_outcome_wraps_errors() -> None:
    env = Env(lambda r: httpx.Response(404, headers=HTML))
    async with env.client:
        bad = await env.crawler.fetch_outcome("https://a.com/x")
    assert not bad.ok and bad.page is None
    assert bad.error is not None and bad.error.kind is FetchErrorKind.HTTP_STATUS


async def test_fetch_outcome_success() -> None:
    env = Env(ok_page)
    async with env.client:
        good = await env.crawler.fetch_outcome("https://a.com/x")
    assert good.ok and good.error is None


# -- 适配器 ---------------------------------------------------------


def test_extract_links() -> None:
    html = """
    <html><head><base href="/docs/"></head><body>
    <a href="guide/intro">相对</a>
    <a href="/abs/path?x=1#frag">根相对</a>
    <a href="https://other.com/p">绝对</a>
    <a href="#top">片段</a>
    <a href="mailto:a@b.com">邮件</a>
    <a href="JavaScript:void(0)">js</a>
    <a href="ftp://x.com/f">ftp</a>
    <a href="">空</a>
    <a>无 href</a>
    <a href="guide/intro">重复</a>
    <a href="  ../up  ">空白</a>
    </body></html>
    """
    assert extract_links(html, "https://a.com/en/page") == [
        "https://a.com/docs/guide/intro",
        "https://a.com/abs/path?x=1#frag",
        "https://other.com/p",
        "https://a.com/up",
    ]


def test_extract_links_without_base_and_bytes_and_garbage() -> None:
    assert extract_links(b'<a href="x">x</a>', "https://a.com/d/e") == ["https://a.com/d/x"]
    assert extract_links("", "https://a.com/") == []
    assert extract_links("<?xml version='1.0' encoding='utf-8'?><a href='/q'>q</a>", "https://a.com/") == [
        "https://a.com/q"
    ]


async def test_docs_adapter_fetch_and_protocol() -> None:
    env = Env(ok_page)
    adapter = DocsSiteAdapter(env.crawler, "cn.vuejs.org")
    assert isinstance(adapter, SourceAdapter)
    assert adapter.site_key == "cn.vuejs.org"
    assert adapter.requires_browser is False
    assert adapter.author_selectors() == []
    assert adapter.author_is_official({}) is False
    assert adapter.main_node_selectors()
    async with env.client:
        assert await adapter.discover("前端", ["vue"], 10) == []
        page = await adapter.fetch("https://a.com/docs/x")
        with pytest.raises(FetchError):
            await adapter.fetch("ftp://a.com/x")
    assert page.status_code == 200
    assert adapter.extract_links('<a href="/y">y</a>', "https://a.com/") == ["https://a.com/y"]


def test_candidate_and_adapter_base_defaults() -> None:
    c = Candidate(url="https://a.com/p", title="t", site_key="a")
    assert c.account_token is None and c.author is None and dict(c.extra) == {}
    base = AdapterBase()
    assert base.requires_browser is False
    assert base.main_node_selectors() == [] and base.author_selectors() == []
    with pytest.raises(NotImplementedError):
        asyncio.run(base.fetch("https://a.com/"))
