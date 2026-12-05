"""今日头条（web.toutiao.com）指定账号适配器（需求 14.1、14.2、14.10、15.7；设计 5.1；风险 R4）。

**真实站点核实结论**（用 Playwright 脚本实际访问白名单用户页与其一篇文章，共 2 个页面，其余只取 robots.txt）：

- **纯 HTTP 取不到内容**：用户页与文章页都由前端渲染并带 ``_signature`` / ``tt-anti-token`` / ``ttwid`` 等反爬签名，
  必须用浏览器渲染（httpx 抓到的是空壳）。
- **无头浏览器的默认 User-Agent 会拿到空白页**：Playwright 默认的 ``HeadlessChrome`` UA 渲染出的文档只有
  ``<html><head></head><body></body></html>``；换成普通 Chrome UA（``Mozilla/5.0 ... Chrome/130 Safari/537.36``）后用户页与
  文章页都能正常渲染（无头模式即可，无需有头浏览器、登录态或代理——仅本机一次实测，不保证长期有效）。
  渲染时页面会发出若干 ``net::ERR_SSL_PROTOCOL_ERROR`` 的静态资源请求与验证码脚本请求，不影响正文。
- **用户页**（``/c/user/token/<token>/?wid=...&tab=all``）：文章卡片
  ``.profile-article-card-wrapper > .feed-card-wrapper.feed-card-article-wrapper``，标题链接
  ``a.title[href="/article/<19 位数字 ID>/"]``（带 ``title`` / ``aria-label``），封面 ``.feed-card-cover a`` 与评论
  ``a[href$="#comment"]`` 指向同一篇；阅读数在 ``.profile-feed-card-tools-text``。首屏约十几篇，更多靠向下滚动加载；
  卡片里没有发布时间。微头条 / 视频等其他卡片类型的链接不是 ``/article/`` 形式，本适配器不收录。
- **文章页**（``/article/<id>/``）：``.article-content > h1`` 为标题，``.article-meta`` 内第一个 ``<span>`` 是发布时间
  （``2026-10-24 02:36``，推定为北京时间），``.article-meta .name a`` 是作者名，其 ``href`` 为
  ``/c/user/token/<token>/?source=tuwen_detail``——**文章归属账号 token 可直接从文章页读出**，用来校验"仅抓取白名单账号"
  （需求 14.2）；正文是 ``article.tt-article-content``（含 ``<p>``、``<ul>``、``<img>``）。
- **robots.txt**：``web.toutiao.com/robots.txt`` 对 ``User-agent: *`` 写的是 ``Disallow: /``（只对 Baiduspider 开放
  ``/article/`` 等），因此按项目约定（需求 14.10：robots 禁止在每日更新中计"抓取失败"）本适配器**默认遵守 robots，
  在生产环境里每个请求都会以"robots 禁止"失败，即头条候选全部计"抓取失败"**。这是核实出的真实冲突：
  若要真正抓取，需要用户确认放宽（构造参数 ``respect_robots=False``）或改用其他来源；未获确认前不绕过。

**设计**：

- 浏览器渲染抽象为 ``BrowserRenderer.render(url, wait_selector, scroll_times) -> html``，单元测试注入假渲染器，不依赖浏览器与网络。
  默认实现 ``PlaywrightRenderer`` 在**独立的守护线程**里运行自己的事件循环：Windows 上 Playwright 需要
  ``ProactorEventLoop``（要启动浏览器子进程），而 psycopg 异步需要 ``SelectorEventLoop``，两者不能同循环，
  因此浏览器线程使用独立的 Proactor 循环，主循环只通过 ``asyncio.wrap_future`` 等待结果，不阻塞也不共享循环。
- 渲染 / 签名失效 / 验证码（等不到预期选择器）/ 超时都转换成 ``FetchError``（``discover`` 记入 ``last_errors``，
  ``fetch`` 直接抛出），调用方计"抓取失败"，不影响其他站点（风险 R4）。
- ``discover``：渲染用户页 → ``parse_user_page`` 取 ``/article/<id>/`` 链接与标题 → 白名单校验 → 标题关键词过滤；
  同一适配器实例对用户页列表缓存 ``listing_ttl`` 秒，四个主题连续调用只渲染一次。
- ``fetch``：只接受 ``https://web.toutiao.com/article/<id>/`` 形式的 URL；渲染后把文章页读出的发布时间 / 作者以
  ``<meta>`` 注入 HTML（供 ``parse_html`` 取元数据），并在 ``RawPage.headers["x-account-token"]`` 给出文章归属账号 token。
  **调用方须用 ``is_whitelisted(url, account_token=page.headers["x-account-token"])`` 复核**；归属其他账号（或读不出
  token）的文章不通过，应计"非白名单"而不是"抓取失败"，所以 ``fetch`` 本身不因账号不符而抛错。
- 头条为技术团队站，按需求 15.7 不做作者官方认证检查，``author_is_official`` 恒为 ``False``。

**局限**：

- 页面结构、签名与反爬策略随时可能变化，是最易失效的环节（风险 R4）；结构不符时返回空列表 / 抓取失败，不伪造数据。
- 用户页只滚动 ``scroll_times`` 次（默认 2），超出的历史文章不会被发现；卡片没有发布时间，候选的 ``published_at`` 为 None，
  发布时间在抓取文章页后才有。
- 文章发布时间按北京时间（+08:00）解释，未能在站点上独立验证时区。
- 关键词过滤只看标题（卡片无摘要），不做语义分类，主题归属由下游 Topic_Classifier 判定。
- 能否用无头浏览器稳定通过反爬仅有一次实测；若出现验证码页，表现为等不到选择器而失败。
"""

from __future__ import annotations

import asyncio
import logging
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urljoin, urlsplit

import lxml.html

from app.content.url_norm import normalize_url
from app.crawl.adapters.base import (
    AdapterBase,
    Candidate,
    FetchError,
    FetchErrorKind,
    RawPage,
)
from app.crawl.adapters.meituan import keyword_match, resolve_keywords
from app.crawl.crawler import Crawler
from app.crawl.rate_limit import HostRateLimiter
from app.crawl.robots import RobotsCache
from app.crawl.whitelist import TOUTIAO_ACCOUNT_TOKEN, TOUTIAO_HOST, is_whitelisted

logger = logging.getLogger(__name__)

SITE_KEY = "web.toutiao.com"
USER_PAGE_URL = (
    f"https://{TOUTIAO_HOST}/c/user/token/{TOUTIAO_ACCOUNT_TOKEN}/?wid=1792914114026&tab=all"
)
ARTICLE_URL_TEMPLATE = f"https://{TOUTIAO_HOST}/article/{{article_id}}/"

ACCOUNT_TOKEN_HEADER = "x-account-token"
"""``RawPage.headers`` 中文章归属账号 token 的键；读不出时为空串。"""

USER_PAGE_WAIT_SELECTOR = ".profile-article-card-wrapper"
ARTICLE_WAIT_SELECTOR = "article.tt-article-content"

MAIN_NODE_SELECTORS: tuple[str, ...] = (
    "article.tt-article-content",
    ".article-content article",
    ".article-content",
)
AUTHOR_SELECTORS: tuple[str, ...] = (".article-meta .name a", ".article-meta .name")

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/130.0.0.0 Safari/537.36"
)
"""普通 Chrome UA：Playwright 默认的 HeadlessChrome UA 会拿到空白页（见模块文档字符串）。"""

DEFAULT_SCROLL_TIMES = 2
DEFAULT_LISTING_TTL = 300.0
RENDER_TOTAL_TIMEOUT = 90.0
"""单次渲染（含浏览器启动）的总超时秒数。"""

_ARTICLE_PATH_RE = re.compile(r"^/article/(\d{5,25})/?$")
_TOKEN_HREF_RE = re.compile(r"/c/user/token/([^/?#]+)")
_PUBLISHED_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})(?::(\d{2}))?")
_HEAD_RE = re.compile(r"<head[^>]*>", re.IGNORECASE)


# ---------------------------------------------------------------- 页面解析


def _text(el: Any) -> str:
    return " ".join("".join(el.itertext()).split())


def _parse(html: bytes | str) -> Any | None:
    try:
        return lxml.html.document_fromstring(html)
    except ValueError:
        if isinstance(html, str):
            try:
                return lxml.html.document_fromstring(html.encode("utf-8"))
            except Exception:  # noqa: BLE001
                return None
        return None
    except Exception:  # noqa: BLE001 - 空文档 / 无法解析
        return None


def article_id_of(url: str) -> str | None:
    """从 ``/article/<id>/`` 形式的头条文章 URL 取 ID；主机不是 ``web.toutiao.com`` 或路径不符时返回 None。"""
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or (parts.hostname or "").lower() != TOUTIAO_HOST:
        return None
    m = _ARTICLE_PATH_RE.match(parts.path)
    return m.group(1) if m else None


def parse_user_page(html: bytes | str, base_url: str = USER_PAGE_URL) -> list[dict[str, Any]]:
    """解析渲染后的用户页，返回按出现顺序去重的文章条目；无法解析时返回空列表，不抛异常。

    条目字段：``url``（规范为 ``https://web.toutiao.com/article/<id>/``）、``title``、``article_id``。
    只收录 ``/article/<id>/`` 链接（微头条、视频等忽略）；标题取链接的文本，缺失时取 ``title`` / ``aria-label`` 属性，
    同一文章的多个链接（封面、标题、评论）合并，以第一个有标题的为准。
    """
    root = _parse(html)
    if root is None:
        return []
    order: list[str] = []
    titles: dict[str, str] = {}
    for a in root.iter("a"):
        href = (a.get("href") or "").strip()
        if not href or href.startswith("#"):
            continue
        try:
            absolute = urljoin(base_url, href)
        except ValueError:
            continue
        # 站内相对链接解析到 web.toutiao.com；站外 / 其他主机的 /article/ 不是该账号的文章
        article_id = article_id_of(absolute)
        if article_id is None:
            continue
        title = " ".join(
            (_text(a) or a.get("title") or a.get("aria-label") or "").split()
        )
        if article_id not in titles:
            order.append(article_id)
            titles[article_id] = ""
        if title and not titles[article_id]:
            titles[article_id] = title
    return [
        {
            "url": ARTICLE_URL_TEMPLATE.format(article_id=i),
            "title": titles[i],
            "article_id": i,
        }
        for i in order
        if titles[i]
    ]


def extract_article_meta(html: bytes | str) -> dict[str, Any]:
    """从渲染后的文章页提取标题、作者、作者账号 token 与发布时间；缺失字段为 None，不抛异常。

    返回键：``title``、``author``、``account_token``、``published_at``（ISO 8601，按北京时间 +08:00 解释）。
    """
    meta: dict[str, Any] = {"title": None, "author": None, "account_token": None, "published_at": None}
    root = _parse(html)
    if root is None:
        return meta
    h1 = root.cssselect(".article-content > h1") or root.cssselect("h1")
    if h1 and _text(h1[0]):
        meta["title"] = _text(h1[0])
    container = root.cssselect(".article-meta")
    if container:
        box = container[0]
        for span in box.iter("span"):
            m = _PUBLISHED_RE.search(_text(span))
            if m:
                y, mo, d, h, mi, s = m.groups()
                meta["published_at"] = f"{y}-{mo}-{d}T{h}:{mi}:{s or '00'}+08:00"
                break
        for a in box.cssselect(".name a"):
            tm = _TOKEN_HREF_RE.search(a.get("href") or "")
            if tm:
                meta["account_token"] = tm.group(1)
            if _text(a):
                meta["author"] = _text(a)
            break
        if meta["author"] is None:
            names = box.cssselect(".name")
            if names and _text(names[0]):
                meta["author"] = _text(names[0])
    return meta


def inject_meta(html: str, meta: Mapping[str, Any]) -> str:
    """把发布时间与作者以 ``<meta>`` 写进 ``<head>``，供 ``parse_html`` 读取；没有 ``<head>`` 或无可写入字段时原样返回。"""
    tags: list[str] = []
    published = meta.get("published_at")
    if isinstance(published, str) and published:
        tags.append(f'<meta property="article:published_time" content="{_attr(published)}">')
    author = meta.get("author")
    if isinstance(author, str) and author:
        tags.append(f'<meta name="author" content="{_attr(author)}">')
    m = _HEAD_RE.search(html)
    if not tags or m is None:
        return html
    return html[: m.end()] + "".join(tags) + html[m.end():]


def _attr(value: str) -> str:
    return (
        value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")
    )


# ---------------------------------------------------------------- 浏览器渲染


class RenderError(Exception):
    """浏览器渲染失败（启动失败、导航超时、等不到预期元素、验证码 / 签名失效等）。"""


@runtime_checkable
class BrowserRenderer(Protocol):
    """浏览器渲染抽象：返回渲染完成后的 HTML。失败抛出 ``RenderError``。"""

    async def render(self, url: str, *, wait_selector: str, scroll_times: int = 0) -> str: ...

    async def aclose(self) -> None: ...


def _new_browser_loop() -> asyncio.AbstractEventLoop:
    """浏览器线程专用事件循环：Windows 上 Playwright 需要 ProactorEventLoop（与 psycopg 的 Selector 循环隔离）。"""
    if sys.platform == "win32":
        return asyncio.ProactorEventLoop()
    return asyncio.new_event_loop()


class PlaywrightRenderer:
    """在独立守护线程（独立事件循环）里运行 Playwright 的渲染器。

    - 线程与浏览器在第一次 ``render`` 时惰性启动；浏览器断开后下次渲染自动重启；
    - 每次渲染使用全新的浏览上下文（无 cookie 共享），渲染完即关闭；
    - ``aclose`` 关闭浏览器、停止事件循环并等待线程结束。
    """

    def __init__(
        self,
        *,
        headless: bool = True,
        user_agent: str = DEFAULT_USER_AGENT,
        wait_timeout: float = 45.0,
        total_timeout: float = RENDER_TOTAL_TIMEOUT,
        scroll_pause: float = 1.0,
    ) -> None:
        self._headless = headless
        self._user_agent = user_agent
        self._wait_timeout = wait_timeout
        self._total_timeout = total_timeout
        self._scroll_pause = scroll_pause
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._playwright: Any = None
        self._browser: Any = None

    # -- 主循环侧 -----------------------------------------------------

    def _ensure_thread(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and self._thread is not None and self._thread.is_alive():
                return self._loop
            ready = threading.Event()
            holder: dict[str, asyncio.AbstractEventLoop] = {}

            def run() -> None:
                loop = _new_browser_loop()
                asyncio.set_event_loop(loop)
                holder["loop"] = loop
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    loop.close()

            thread = threading.Thread(target=run, name="toutiao-playwright", daemon=True)
            thread.start()
            ready.wait()
            self._thread, self._loop = thread, holder["loop"]
            return self._loop

    async def render(self, url: str, *, wait_selector: str, scroll_times: int = 0) -> str:
        loop = self._ensure_thread()
        future = asyncio.run_coroutine_threadsafe(
            self._render(url, wait_selector, scroll_times), loop
        )
        try:
            return await asyncio.wait_for(asyncio.wrap_future(future), self._total_timeout)
        except TimeoutError as exc:
            future.cancel()
            raise RenderError(f"渲染超过 {self._total_timeout:g} 秒") from exc
        except RenderError:
            raise
        except asyncio.CancelledError:
            future.cancel()
            raise
        except Exception as exc:  # noqa: BLE001 - Playwright 的各种异常统一为渲染失败
            raise RenderError(f"{type(exc).__name__}: {exc}") from exc

    async def aclose(self) -> None:
        with self._lock:
            loop, thread = self._loop, self._thread
            self._loop = self._thread = None
        if loop is None or thread is None:
            return
        if thread.is_alive():
            try:
                fut = asyncio.run_coroutine_threadsafe(self._shutdown(), loop)
                await asyncio.wait_for(asyncio.wrap_future(fut), 15.0)
            except Exception:  # noqa: BLE001 - 关闭阶段的失败不影响调用方
                logger.warning("关闭 Playwright 浏览器失败", exc_info=True)
            loop.call_soon_threadsafe(loop.stop)
            await asyncio.to_thread(thread.join, 10.0)

    # -- 浏览器线程侧 -------------------------------------------------

    async def _ensure_browser(self) -> Any:
        if self._browser is not None and self._browser.is_connected():
            return self._browser
        from playwright.async_api import async_playwright  # 惰性导入：未渲染时不加载 Playwright

        if self._playwright is None:
            self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=self._headless)
        return self._browser

    async def _render(self, url: str, wait_selector: str, scroll_times: int) -> str:
        browser = await self._ensure_browser()
        context = await browser.new_context(locale="zh-CN", user_agent=self._user_agent)
        try:
            page = await context.new_page()
            await page.goto(url, wait_until="domcontentloaded", timeout=self._wait_timeout * 1000)
            try:
                await page.wait_for_selector(wait_selector, timeout=self._wait_timeout * 1000)
            except Exception as exc:  # noqa: BLE001
                raise RenderError(
                    f"等待 {wait_selector!r} 超时，签名失效或出现验证码页（页面标题 {await page.title()!r}）"
                ) from exc
            for _ in range(max(0, scroll_times)):
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await page.wait_for_timeout(int(self._scroll_pause * 1000))
            return await page.content()
        finally:
            await context.close()

    async def _shutdown(self) -> None:
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None


# ---------------------------------------------------------------- 适配器


class ToutiaoAdapter(AdapterBase):
    """头条白名单账号适配器：用浏览器渲染用户页发现候选、渲染文章页取正文。"""

    site_key = SITE_KEY
    requires_browser = True

    def __init__(
        self,
        crawler: Crawler,
        *,
        renderer: BrowserRenderer | None = None,
        robots: RobotsCache | None = None,
        limiter: HostRateLimiter | None = None,
        respect_robots: bool = True,
        user_page_url: str = USER_PAGE_URL,
        scroll_times: int = DEFAULT_SCROLL_TIMES,
        listing_ttl: float = DEFAULT_LISTING_TTL,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._renderer: BrowserRenderer = renderer if renderer is not None else PlaywrightRenderer()
        self._owns_renderer = renderer is None
        # 与 Crawler 共用 robots 缓存与限速器，使头条请求同样受 robots / 1 秒间隔约束
        self._robots = robots if robots is not None else getattr(crawler, "_robots", None)
        self._limiter = limiter if limiter is not None else getattr(crawler, "_limiter", None)
        self._respect_robots = respect_robots
        self._user_page_url = user_page_url
        self._scroll_times = scroll_times
        self._listing_ttl = listing_ttl
        self._clock = clock
        self._listing: tuple[float, list[dict[str, Any]]] | None = None
        self.last_errors: list[FetchError] = []
        """最近一次 ``discover`` 中发生的抓取 / 渲染失败（供调用方记入"抓取失败"）。"""

    async def aclose(self) -> None:
        """关闭自建的渲染器（注入的渲染器由注入方关闭）。"""
        if self._owns_renderer:
            await self._renderer.aclose()

    # -- 内部 ---------------------------------------------------------

    async def _guarded_render(self, url: str, wait_selector: str, scroll_times: int) -> str:
        """前置检查（URL 合法 → robots → 限速）后渲染；任何失败抛出 ``FetchError``。"""
        norm = normalize_url(url)
        if not norm.valid:
            raise FetchError(FetchErrorKind.INVALID_URL, url, norm.detail or "")
        netloc = urlsplit(url).netloc.lower()
        if self._respect_robots and self._robots is not None:
            if not await self._robots.allowed(url):
                raise FetchError(FetchErrorKind.ROBOTS_DENIED, url)
        if self._limiter is not None:
            delay = self._robots.crawl_delay(netloc) if self._robots is not None else None
            await self._limiter.acquire(netloc, delay)
        try:
            return await self._renderer.render(
                url, wait_selector=wait_selector, scroll_times=scroll_times
            )
        except RenderError as exc:
            raise FetchError(FetchErrorKind.NETWORK_ERROR, url, f"头条渲染失败：{exc}") from exc
        except FetchError:
            raise
        except Exception as exc:  # noqa: BLE001 - 假渲染器 / 未预期异常也按抓取失败处理
            raise FetchError(
                FetchErrorKind.NETWORK_ERROR, url, f"头条渲染失败：{type(exc).__name__}: {exc}"
            ) from exc

    async def _listing_items(self) -> list[dict[str, Any]]:
        now = self._clock()
        if self._listing is not None and now - self._listing[0] < self._listing_ttl:
            return self._listing[1]
        if not is_whitelisted(self._user_page_url, account_token=TOUTIAO_ACCOUNT_TOKEN):
            # 用户页 URL 自带 token，不是白名单账号则不请求
            raise FetchError(FetchErrorKind.INVALID_URL, self._user_page_url, "不是白名单账号用户页")
        html = await self._guarded_render(
            self._user_page_url, USER_PAGE_WAIT_SELECTOR, self._scroll_times
        )
        items = parse_user_page(html, self._user_page_url)
        if not items:
            raise FetchError(
                FetchErrorKind.UNSUPPORTED_CONTENT_TYPE,
                self._user_page_url,
                "头条用户页未解析出文章（页面结构变化或签名失效）",
            )
        self._listing = (now, items)
        return items

    # -- SourceAdapter ------------------------------------------------

    async def discover(self, topic: str, keywords: list[str], limit: int) -> list[Candidate]:
        self.last_errors = []
        if limit <= 0:
            return []
        try:
            items = await self._listing_items()
        except FetchError as exc:
            self.last_errors.append(exc)
            logger.warning("头条用户页抓取失败：%s", exc.reason)
            return []
        kws = resolve_keywords(topic, keywords)
        out: list[Candidate] = []
        for item in items:
            if not is_whitelisted(item["url"], account_token=TOUTIAO_ACCOUNT_TOKEN):
                continue
            if not keyword_match(item["title"], kws):
                continue
            out.append(
                Candidate(
                    url=item["url"],
                    title=item["title"],
                    site_key=SITE_KEY,
                    account_token=TOUTIAO_ACCOUNT_TOKEN,
                    extra={"topic": topic, "article_id": item["article_id"]},
                )
            )
            if len(out) >= limit:
                break
        return out

    async def fetch(self, url: str) -> RawPage:
        if article_id_of(url) is None:
            raise FetchError(FetchErrorKind.INVALID_URL, url, "不是 web.toutiao.com 文章页")
        html = await self._guarded_render(url, ARTICLE_WAIT_SELECTOR, 0)
        meta = extract_article_meta(html)
        html = inject_meta(html, meta)
        return RawPage(
            url=url,
            final_url=url,
            status_code=200,
            headers={
                "content-type": "text/html; charset=utf-8",
                ACCOUNT_TOKEN_HEADER: meta["account_token"] or "",
            },
            content=html.encode("utf-8"),
            fetched_at=time.time(),
        )

    def main_node_selectors(self) -> list[str]:
        return list(MAIN_NODE_SELECTORS)

    def author_selectors(self) -> list[str]:
        return list(AUTHOR_SELECTORS)

    def author_is_official(self, meta: Mapping[str, Any]) -> bool:
        """技术团队站不做作者检查（需求 15.7），恒为 False。"""
        return False
