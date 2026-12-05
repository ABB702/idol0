"""httpx 异步抓取器（需求 12.5、14.10、22.14；设计 Property 30）。

每次请求（含重定向的每一跳）依次执行：

1. URL 合法性（``normalize_url``；非法 → ``INVALID_URL``，不发请求）；
2. ``await robots.allowed(url)``（False → ``ROBOTS_DENIED``，不发请求）；
3. ``await limiter.acquire(host, robots.crawl_delay(host))``（相邻请求间隔不少于 ``max(1.0, Crawl-delay)``）；
4. 发起总超时 30 秒的请求。

取舍与约定：

- **重定向**：手动跟随，最多 5 次；每一跳都重复 1–3 步，因此重定向后的最终 URL 同样受 robots 与限速约束
  （重定向目标不合法 / 被禁止时分别以 ``INVALID_URL`` / ``ROBOTS_DENIED`` 失败，``FetchError.url`` 为该跳 URL）。
- **超时**：每一跳的"发起请求 + 读完响应体"总时长不超过 30 秒（``asyncio.timeout``）；限速等待与 robots
  获取不计入。
- **请求 URL**：使用调用方传入的原始 URL（不是规范化后的 URL），避免规范化（去末尾斜杠等）改变服务端语义；
  规范化仅用于合法性判断。
- **响应**：只接受 2xx；``Content-Type`` 必须是 ``text/html`` 或 ``application/xhtml+xml``（缺失视为不受支持）；
  响应体（解压后）不得超过 5 MiB，超出算失败，不返回截断内容。
- 所有失败都以 ``FetchError`` 抛出，不吞掉；``fetch_outcome`` 提供不抛异常的包装。
- HTTP 客户端、robots、限速器与时钟均可注入；未注入时自行创建（自建的客户端由 ``aclose`` 关闭）。
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx

from app.content.url_norm import normalize_url
from app.crawl.adapters.base import FetchError, FetchErrorKind, RawPage
from app.crawl.rate_limit import HostRateLimiter
from app.crawl.robots import USER_AGENT, RobotsCache

REQUEST_TIMEOUT_SECONDS = 30.0
MAX_REDIRECTS = 5
MAX_BODY_BYTES = 5 * 1024 * 1024
ACCEPT_LANGUAGE = "zh-CN,zh;q=0.9,en;q=0.8"
ACCEPT = "text/html,application/xhtml+xml;q=0.9"
ACCEPTED_CONTENT_TYPES = frozenset({"text/html", "application/xhtml+xml"})
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


@dataclass(frozen=True, slots=True)
class FetchOutcome:
    """``Crawler.fetch_outcome`` 的结果：``page`` 与 ``error`` 恰有一个非 None。"""

    page: RawPage | None = None
    error: FetchError | None = None

    @property
    def ok(self) -> bool:
        return self.page is not None


class Crawler:
    """带 robots 与限速的异步抓取器。"""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        robots: RobotsCache | None = None,
        limiter: HostRateLimiter | None = None,
        clock: Callable[[], float] = time.time,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
        max_redirects: int = MAX_REDIRECTS,
        max_body_bytes: int = MAX_BODY_BYTES,
    ) -> None:
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient()
        self._robots = robots if robots is not None else RobotsCache(self._client)
        self._limiter = limiter if limiter is not None else HostRateLimiter()
        self._clock = clock
        self._timeout = timeout
        self._max_redirects = max_redirects
        self._max_body_bytes = max_body_bytes

    async def aclose(self) -> None:
        """关闭自建的 HTTP 客户端（注入的客户端由注入方负责关闭）。"""
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> Crawler:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def fetch(self, url: str) -> RawPage:
        """抓取页面；任何失败都抛出 ``FetchError``。"""
        current = url
        for hop in range(self._max_redirects + 1):
            status, headers, body, location = await self._fetch_hop(current)
            if location is None:
                return RawPage(
                    url=url,
                    final_url=current,
                    status_code=status,
                    headers=headers,
                    content=body,
                    fetched_at=self._clock(),
                )
            if hop == self._max_redirects:
                break
            current = urljoin(current, location)
        raise FetchError(
            FetchErrorKind.TOO_MANY_REDIRECTS,
            current,
            f"超过 {self._max_redirects} 次",
        )

    async def fetch_outcome(self, url: str) -> FetchOutcome:
        """``fetch`` 的不抛异常版本：成功返回 ``page``，失败返回 ``error``。"""
        try:
            return FetchOutcome(page=await self.fetch(url))
        except FetchError as exc:
            return FetchOutcome(error=exc)

    async def post_json(
        self,
        url: str,
        payload: object,
        *,
        headers: dict[str, str] | None = None,
    ) -> object:
        """以 JSON 请求体 POST 站点公开接口并返回解析后的 JSON（供站点适配器使用，如掘金列表接口）。

        与 ``fetch`` 使用同一套前置检查：URL 合法性 → robots → 按主机限速 → 30 秒总超时；
        不跟随重定向（3xx 按 ``HTTP_STATUS`` 失败）；只接受 2xx；响应体不得超过 5 MiB；
        响应不是合法 JSON 时以 ``UNSUPPORTED_CONTENT_TYPE`` 失败。所有失败以 ``FetchError`` 抛出。
        """
        norm = normalize_url(url)
        if not norm.valid:
            raise FetchError(FetchErrorKind.INVALID_URL, url, norm.detail or "")
        netloc = urlsplit(url).netloc.lower()
        if not await self._robots.allowed(url):
            raise FetchError(FetchErrorKind.ROBOTS_DENIED, url)
        await self._limiter.acquire(netloc, self._robots.crawl_delay(netloc))

        request_headers = {
            "User-Agent": USER_AGENT,
            "Accept-Language": ACCEPT_LANGUAGE,
            "Accept": "application/json",
            **(headers or {}),
        }
        try:
            async with asyncio.timeout(self._timeout):
                async with self._client.stream(
                    "POST",
                    url,
                    json=payload,
                    headers=request_headers,
                    timeout=self._timeout,
                    follow_redirects=False,
                ) as response:
                    if not 200 <= response.status_code < 300:
                        raise FetchError(
                            FetchErrorKind.HTTP_STATUS, url, status_code=response.status_code
                        )
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in response.aiter_bytes():
                        total += len(chunk)
                        if total > self._max_body_bytes:
                            raise FetchError(
                                FetchErrorKind.TOO_LARGE, url, f"超过 {self._max_body_bytes} 字节"
                            )
                        chunks.append(chunk)
        except FetchError:
            raise
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise FetchError(FetchErrorKind.TIMEOUT, url, f"超过 {self._timeout:g} 秒") from exc
        except httpx.InvalidURL as exc:
            raise FetchError(FetchErrorKind.INVALID_URL, url, str(exc)) from exc
        except httpx.HTTPError as exc:
            raise FetchError(
                FetchErrorKind.NETWORK_ERROR, url, f"{type(exc).__name__}: {exc}"
            ) from exc
        try:
            return json.loads(b"".join(chunks))
        except ValueError as exc:
            raise FetchError(
                FetchErrorKind.UNSUPPORTED_CONTENT_TYPE, url, "响应不是合法 JSON"
            ) from exc

    # -- 内部 ---------------------------------------------------------

    async def _fetch_hop(self, url: str) -> tuple[int, dict[str, str], bytes, str | None]:
        """对单个 URL 执行检查并发起一次请求。

        返回 (状态码, 响应头, 响应体, 重定向目标)；重定向目标非 None 时表示需要继续跟随。
        """
        norm = normalize_url(url)
        if not norm.valid:
            raise FetchError(FetchErrorKind.INVALID_URL, url, norm.detail or "")
        netloc = urlsplit(url).netloc.lower()

        if not await self._robots.allowed(url):
            raise FetchError(FetchErrorKind.ROBOTS_DENIED, url)
        await self._limiter.acquire(netloc, self._robots.crawl_delay(netloc))

        try:
            async with asyncio.timeout(self._timeout):
                return await self._request(url)
        except FetchError:
            raise
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise FetchError(FetchErrorKind.TIMEOUT, url, f"超过 {self._timeout:g} 秒") from exc
        except httpx.InvalidURL as exc:
            raise FetchError(FetchErrorKind.INVALID_URL, url, str(exc)) from exc
        except httpx.HTTPError as exc:
            raise FetchError(
                FetchErrorKind.NETWORK_ERROR, url, f"{type(exc).__name__}: {exc}"
            ) from exc

    async def _request(self, url: str) -> tuple[int, dict[str, str], bytes, str | None]:
        headers = {
            "User-Agent": USER_AGENT,
            "Accept-Language": ACCEPT_LANGUAGE,
            "Accept": ACCEPT,
        }
        async with self._client.stream(
            "GET",
            url,
            headers=headers,
            timeout=self._timeout,
            follow_redirects=False,
        ) as response:
            status = response.status_code
            resp_headers = {k.lower(): v for k, v in response.headers.items()}

            location = resp_headers.get("location")
            if status in _REDIRECT_STATUSES and location:
                return status, resp_headers, b"", location.strip()
            if not 200 <= status < 300:
                raise FetchError(FetchErrorKind.HTTP_STATUS, url, status_code=status)

            ctype = resp_headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if ctype not in ACCEPTED_CONTENT_TYPES:
                raise FetchError(
                    FetchErrorKind.UNSUPPORTED_CONTENT_TYPE, url, ctype or "缺少 Content-Type"
                )

            declared = resp_headers.get("content-length", "")
            if declared.isdigit() and int(declared) > self._max_body_bytes:
                raise FetchError(
                    FetchErrorKind.TOO_LARGE, url, f"Content-Length {declared} 字节"
                )

            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > self._max_body_bytes:
                    raise FetchError(
                        FetchErrorKind.TOO_LARGE, url, f"超过 {self._max_body_bytes} 字节"
                    )
                chunks.append(chunk)
            return status, resp_headers, b"".join(chunks), None
