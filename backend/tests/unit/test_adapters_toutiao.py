"""头条适配器单元测试（假渲染器 + httpx.MockTransport，无真实网络）。

夹具由真实用户页 / 文章页结构裁剪而来（结构结论见 ``app.crawl.adapters.toutiao`` 的文档字符串）。
``PlaywrightRenderer`` 只用 ``data:`` URL 做一次本地渲染，验证它能在 SelectorEventLoop 的测试环境里工作。
"""

from __future__ import annotations

import httpx
import pytest

from app.content.document import validate_document
from app.content.parser import parse_html
from app.crawl.adapters.base import CrawlMode, FetchError, FetchErrorKind, SourceAdapter
from app.crawl.adapters.toutiao import (
    ACCOUNT_TOKEN_HEADER,
    PlaywrightRenderer,
    RenderError,
    ToutiaoAdapter,
    article_id_of,
    extract_article_meta,
    parse_user_page,
)
from app.crawl.crawler import Crawler
from app.crawl.rate_limit import HostRateLimiter
from app.crawl.robots import RobotsCache
from app.crawl.whitelist import TOUTIAO_ACCOUNT_TOKEN, is_whitelisted

OTHER_TOKEN = "MS4wLjABAAAAotheraccount"


def card(article_id: str, title: str, *, cover: bool = True) -> str:
    href = f"/article/{article_id}/"
    cover_html = f'<div class="feed-card-cover"><a href="{href}" title="{title}"><img src="//x/a.webp"></a></div>' if cover else ""
    return (
        '<div class="feed-card-wrapper feed-card-article-wrapper"><div class="feed-card-article single-cover">'
        f'{cover_html}<div class="feed-card-article-l">'
        f'<a href="{href}" target="_blank" class="title" aria-label="{title}">{title}</a>'
        f'<div class="left-tools"><div class="profile-feed-card-tools-text">667阅读</div>'
        f'<a href="{href}#comment">6评论</a></div></div></div></div>'
    )


USER_PAGE = (
    "<html><head></head><body><div class=\"profile-tab-feed\"><div class=\"profile-article-card-wrapper\">"
    + card("7699933978874184242", "OpenViking 网关：让任意客户端用上 Agentic 记忆")
    + card("7699439119776236095", "Vue 响应式原理实践", cover=False)
    + card("7699439119776236095", "Vue 响应式原理实践")
    + '<div class="feed-card-wrapper"><a href="/w/123456789012345/">微头条</a></div>'
    + '<div class="feed-card-wrapper"><a href="https://www.toutiao.com/article/7699111111111111111/">别站</a></div>'
    + card("7698000000000000001", "WebRTC 低延迟直播实践")
    + "</div></div></body></html>"
)


def article_page(token: str | None = TOUTIAO_ACCOUNT_TOKEN, date: str = "2026-10-24 02:36") -> str:
    name = (
        f'<span class="name"><a href="/c/user/token/{token}/?source=tuwen_detail">字节跳动技术团队</a></span>'
        if token
        else '<span class="name">匿名</span>'
    )
    return f"""<html><head><title>OpenViking 网关 - 今日头条</title></head><body>
<div class="nav">首页 登录</div>
<div class="article-content"><h1>OpenViking 网关：让任意客户端用上 Agentic 记忆</h1>
<div class="article-meta"><span>{date}</span><span class="dot">·</span>{name}</div>
<div><article class="syl-article-base tt-article-content">
<p>一个项目聊到第三天，你希望 AI 接着上次的结论往下做，而不是重新问一遍背景。要做到这一点，它需要在回答时找到之前的信息。</p>
<p><strong>OpenViking 网关把这些工作接了过来。</strong>它位于客户端和模型服务之间，帮助模型查找和使用 OpenViking 中的记忆。</p>
<ul><li><p>Base URL：改为网关地址。</p></li><li><p>API Key：换成网关密钥。</p></li></ul>
</article></div></div><aside>相关推荐</aside></body></html>"""


class FakeRenderer:
    """记录调用并返回预设 HTML（或抛出预设异常）。"""

    def __init__(self, pages: dict[str, str | Exception]) -> None:
        self.pages = pages
        self.calls: list[tuple[str, str, int]] = []
        self.closed = False

    async def render(self, url: str, *, wait_selector: str, scroll_times: int = 0) -> str:
        self.calls.append((url, wait_selector, scroll_times))
        result = self.pages[url]
        if isinstance(result, Exception):
            raise result
        return result

    async def aclose(self) -> None:
        self.closed = True


def make_crawler(robots_txt: dict[str, str] | None = None) -> tuple[Crawler, httpx.AsyncClient]:
    now = [0.0]

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    def transport(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/robots.txt", "头条适配器不应通过 httpx 请求页面"
        text = (robots_txt or {}).get(request.url.host)
        return httpx.Response(200, text=text) if text is not None else httpx.Response(404, text="")

    client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    crawler = Crawler(
        client,
        robots=RobotsCache(client, clock=lambda: now[0]),
        limiter=HostRateLimiter(clock=lambda: now[0], sleep=fake_sleep),
    )
    return crawler, client


USER_URL = f"https://web.toutiao.com/c/user/token/{TOUTIAO_ACCOUNT_TOKEN}/?wid=1792914114026&tab=all"
ARTICLE_URL = "https://web.toutiao.com/article/7699933978874184242/"


# ---------------------------------------------------------------- 解析


def test_parse_user_page_dedups_and_only_keeps_articles_on_toutiao() -> None:
    items = parse_user_page(USER_PAGE)
    assert [i["article_id"] for i in items] == [
        "7699933978874184242",
        "7699439119776236095",
        "7698000000000000001",
    ]
    assert items[0]["url"] == ARTICLE_URL
    assert items[0]["title"].startswith("OpenViking 网关")
    assert items[1]["title"] == "Vue 响应式原理实践"
    assert all(is_whitelisted(i["url"], account_token=TOUTIAO_ACCOUNT_TOKEN) for i in items)


@pytest.mark.parametrize("html", ["", "<html></html>", b"\xff\xfe not html", "<a href='/article/1/'>x</a>"])
def test_parse_user_page_unrecognised_returns_empty(html: str | bytes) -> None:
    assert parse_user_page(html) == []


def test_extract_article_meta() -> None:
    meta = extract_article_meta(article_page())
    assert meta["title"].startswith("OpenViking 网关")
    assert meta["author"] == "字节跳动技术团队"
    assert meta["account_token"] == TOUTIAO_ACCOUNT_TOKEN
    assert meta["published_at"] == "2026-10-24T02:36:00+08:00"
    missing = extract_article_meta(article_page(token=None, date="昨天"))
    assert missing["account_token"] is None and missing["published_at"] is None
    assert extract_article_meta("")["title"] is None


def test_article_id_of() -> None:
    assert article_id_of(ARTICLE_URL) == "7699933978874184242"
    assert article_id_of("https://web.toutiao.com/article/7699933978874184242") == "7699933978874184242"
    for bad in [
        "https://www.toutiao.com/article/7699933978874184242/",
        "https://evil-web.toutiao.com.cn/article/7699933978874184242/",
        "https://web.toutiao.com/w/7699933978874184242/",
        "https://web.toutiao.com/article/abc/",
        "not a url",
    ]:
        assert article_id_of(bad) is None


# ---------------------------------------------------------------- discover


async def test_discover_filters_by_keywords_and_renders_listing_once() -> None:
    renderer = FakeRenderer({USER_URL: USER_PAGE})
    crawler, client = make_crawler()
    async with client:
        adapter = ToutiaoAdapter(crawler, renderer=renderer)
        assert isinstance(adapter, SourceAdapter) and adapter.requires_browser
        front = await adapter.discover("前端", [], 10)
        av = await adapter.discover("音视频", [], 10)
        ai = await adapter.discover("ai", ["Agentic"], 1)
    assert [c.title for c in front] == ["Vue 响应式原理实践"]
    assert [c.title for c in av] == ["WebRTC 低延迟直播实践"]
    assert [c.url for c in ai] == [ARTICLE_URL]
    assert front[0].account_token == TOUTIAO_ACCOUNT_TOKEN and front[0].site_key == "web.toutiao.com"
    assert len(renderer.calls) == 1  # 三个主题只渲染一次用户页
    assert renderer.calls[0][1] == ".profile-article-card-wrapper" and renderer.calls[0][2] == 2
    assert adapter.last_errors == []


async def test_discover_limit_zero_does_not_render() -> None:
    renderer = FakeRenderer({})
    crawler, client = make_crawler()
    async with client:
        assert await ToutiaoAdapter(crawler, renderer=renderer).discover("ai", [], 0) == []
    assert renderer.calls == []


async def test_discover_listing_cache_expires() -> None:
    now = [0.0]
    renderer = FakeRenderer({USER_URL: USER_PAGE})
    crawler, client = make_crawler()
    async with client:
        adapter = ToutiaoAdapter(crawler, renderer=renderer, listing_ttl=100, clock=lambda: now[0])
        await adapter.discover("前端", [], 5)
        now[0] = 99
        await adapter.discover("前端", [], 5)
        now[0] = 101
        await adapter.discover("前端", [], 5)
    assert len(renderer.calls) == 2


@pytest.mark.parametrize(
    "result",
    [RenderError("等待超时，签名失效"), RuntimeError("browser crashed"), "<html><body>验证码</body></html>"],
)
async def test_discover_render_failure_is_recorded_not_raised(result: str | Exception) -> None:
    renderer = FakeRenderer({USER_URL: result})
    crawler, client = make_crawler()
    async with client:
        adapter = ToutiaoAdapter(crawler, renderer=renderer)
        assert await adapter.discover("ai", [], 5) == []
    assert len(adapter.last_errors) == 1
    assert adapter.last_errors[0].discard_category(CrawlMode.DAILY_UPDATE) == "抓取失败"


async def test_discover_failure_clears_on_next_success() -> None:
    renderer = FakeRenderer({USER_URL: RenderError("x")})
    crawler, client = make_crawler()
    async with client:
        adapter = ToutiaoAdapter(crawler, renderer=renderer)
        await adapter.discover("ai", [], 5)
        assert len(adapter.last_errors) == 1
        renderer.pages[USER_URL] = USER_PAGE
        assert await adapter.discover("前端", [], 5)
        assert adapter.last_errors == []


async def test_robots_disallow_all_blocks_rendering() -> None:
    """真实站点对 User-agent: * 写 Disallow: /：默认遵守，候选与文章都按"抓取失败"返回，且不启动浏览器。"""
    renderer = FakeRenderer({USER_URL: USER_PAGE, ARTICLE_URL: article_page()})
    crawler, client = make_crawler({"web.toutiao.com": "User-agent: *\nallow:/$\nDisallow: /"})
    async with client:
        adapter = ToutiaoAdapter(crawler, renderer=renderer)
        assert await adapter.discover("前端", [], 5) == []
        assert [e.kind for e in adapter.last_errors] == [FetchErrorKind.ROBOTS_DENIED]
        with pytest.raises(FetchError) as ei:
            await adapter.fetch(ARTICLE_URL)
        assert ei.value.kind is FetchErrorKind.ROBOTS_DENIED
        assert adapter.last_errors[0].discard_category(CrawlMode.DAILY_UPDATE) == "抓取失败"
        # 显式放宽后才渲染
        relaxed = ToutiaoAdapter(crawler, renderer=renderer, respect_robots=False)
        assert await relaxed.discover("前端", [], 5)
    assert len(renderer.calls) == 1


# ---------------------------------------------------------------- fetch


async def test_fetch_and_parse_article_page() -> None:
    renderer = FakeRenderer({ARTICLE_URL: article_page()})
    crawler, client = make_crawler()
    async with client:
        adapter = ToutiaoAdapter(crawler, renderer=renderer)
        page = await adapter.fetch(ARTICLE_URL)
    assert renderer.calls == [(ARTICLE_URL, "article.tt-article-content", 0)]
    assert page.status_code == 200 and page.headers[ACCOUNT_TOKEN_HEADER] == TOUTIAO_ACCOUNT_TOKEN
    assert is_whitelisted(page.final_url, account_token=page.headers[ACCOUNT_TOKEN_HEADER])
    doc = parse_html(
        page.content,
        page.headers,
        page.final_url,
        main_node_selectors=adapter.main_node_selectors(),
        author_selectors=adapter.author_selectors(),
    )
    assert validate_document(doc) == []
    text = repr(doc.blocks)
    assert "接着上次的结论" in text and "API Key" in text
    assert "相关推荐" not in text and "首页 登录" not in text
    assert doc.meta.author == "字节跳动技术团队"
    assert doc.meta.published_at is not None and doc.meta.published_at.startswith("2026-10-2")
    assert adapter.author_is_official({"anything": True}) is False


async def test_fetch_other_account_article_is_not_whitelisted_but_not_a_fetch_error() -> None:
    renderer = FakeRenderer({ARTICLE_URL: article_page(token=OTHER_TOKEN)})
    crawler, client = make_crawler()
    async with client:
        page = await ToutiaoAdapter(crawler, renderer=renderer).fetch(ARTICLE_URL)
    token = page.headers[ACCOUNT_TOKEN_HEADER]
    assert token == OTHER_TOKEN
    assert not is_whitelisted(page.final_url, account_token=token)
    # 读不出归属账号时同样不通过白名单
    renderer.pages[ARTICLE_URL] = article_page(token=None)
    crawler, client = make_crawler()
    async with client:
        page = await ToutiaoAdapter(crawler, renderer=renderer).fetch(ARTICLE_URL)
    assert page.headers[ACCOUNT_TOKEN_HEADER] == ""
    assert not is_whitelisted(page.final_url, account_token=page.headers[ACCOUNT_TOKEN_HEADER] or None)


@pytest.mark.parametrize(
    "url", ["https://www.toutiao.com/article/7699933978874184242/", "https://juejin.cn/post/1", "ftp://x"]
)
async def test_fetch_rejects_non_article_urls_without_rendering(url: str) -> None:
    renderer = FakeRenderer({})
    crawler, client = make_crawler()
    async with client:
        with pytest.raises(FetchError) as ei:
            await ToutiaoAdapter(crawler, renderer=renderer).fetch(url)
    assert ei.value.kind is FetchErrorKind.INVALID_URL and renderer.calls == []


async def test_fetch_render_failure_raises_fetch_error() -> None:
    renderer = FakeRenderer({ARTICLE_URL: RenderError("等待超时")})
    crawler, client = make_crawler()
    async with client:
        with pytest.raises(FetchError) as ei:
            await ToutiaoAdapter(crawler, renderer=renderer).fetch(ARTICLE_URL)
    assert ei.value.kind is FetchErrorKind.NETWORK_ERROR and "头条渲染失败" in ei.value.reason
    assert ei.value.discard_category(CrawlMode.DAILY_UPDATE) == "抓取失败"


async def test_aclose_only_closes_owned_renderer() -> None:
    renderer = FakeRenderer({})
    crawler, client = make_crawler()
    async with client:
        await ToutiaoAdapter(crawler, renderer=renderer).aclose()
    assert renderer.closed is False


# ---------------------------------------------------------------- 真实浏览器（仅本地 data: URL）


async def test_playwright_renderer_runs_in_isolated_loop_on_local_page() -> None:
    renderer = PlaywrightRenderer(wait_timeout=15, total_timeout=60, scroll_pause=0.05)
    html = "<html><body><div id='late'></div><script>setTimeout(()=>{document.getElementById('late').innerHTML='<p class=ready>渲染完成</p>'},200)</script></body></html>"
    try:
        try:
            out = await renderer.render("data:text/html;charset=utf-8," + html, wait_selector="p.ready", scroll_times=1)
        except RenderError as exc:
            if "BrowserType.launch" in str(exc) or "Executable doesn't exist" in str(exc):
                pytest.skip(f"本机没有可用的 Chromium：{exc}")
            raise
        assert "渲染完成" in out
        with pytest.raises(RenderError):
            await renderer.render("data:text/html,<p>nothing</p>", wait_selector="p.never")
    finally:
        await renderer.aclose()
