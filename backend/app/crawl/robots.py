"""robots.txt 缓存（需求 12.5、14.10）。

- 以 ``urllib.robotparser`` 解析，按主机缓存规则，User-Agent 固定为 ``idol0-bot/1.0``。
- robots.txt 返回 4xx 视为无限制（允许）；网络错误、超时或 5xx（以及无法处理的 1xx/3xx）
  按 RFC 9309 的保守处理视为全部禁止。
- HTTP 抓取通过可注入的 ``httpx.AsyncClient``，缓存 TTL 的时钟可注入。
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

USER_AGENT = "idol0-bot/1.0"
# robots.txt 请求自身的总超时（秒）
ROBOTS_TIMEOUT_SECONDS = 30.0
# 成功获取（含 4xx 无限制）的缓存时长：24 小时
DEFAULT_TTL_SECONDS = 24 * 3600.0
# 获取失败（全部禁止）的缓存时长：较短，便于站点恢复后尽快重试
DEFAULT_ERROR_TTL_SECONDS = 300.0
# RFC 9309 要求至少解析前 500 KiB
MAX_ROBOTS_BYTES = 512 * 1024


class _Entry:
    __slots__ = ("parser", "expires_at")

    def __init__(self, parser: RobotFileParser, expires_at: float) -> None:
        self.parser = parser
        self.expires_at = expires_at


def _host_key(netloc: str) -> str:
    return netloc.strip().lower()


class RobotsCache:
    """按主机缓存 robots.txt 规则。"""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        user_agent: str = USER_AGENT,
        ttl: float = DEFAULT_TTL_SECONDS,
        error_ttl: float = DEFAULT_ERROR_TTL_SECONDS,
        timeout: float = ROBOTS_TIMEOUT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._user_agent = user_agent
        self._ttl = ttl
        self._error_ttl = error_ttl
        self._timeout = timeout
        self._clock = clock
        self._entries: dict[str, _Entry] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def allowed(self, url: str) -> bool:
        """URL 是否允许抓取；非 http/https 或缺少主机的 URL 一律返回 False。"""
        try:
            parts = urlsplit(url)
            netloc = parts.netloc
            scheme = parts.scheme.lower()
        except ValueError:
            return False
        if scheme not in ("http", "https") or not parts.hostname:
            return False
        parser = await self._get_parser(scheme, netloc)
        return parser.can_fetch(self._user_agent, url)

    def crawl_delay(self, host: str) -> float | None:
        """返回已缓存（且未过期）规则中对本 User-Agent 的 Crawl-delay（秒）；未知或未设置返回 None。"""
        entry = self._entries.get(_host_key(host))
        if entry is None or self._clock() >= entry.expires_at:
            return None
        if entry.parser.disallow_all:
            return None
        try:
            delay = entry.parser.crawl_delay(self._user_agent)
        except (ValueError, TypeError):
            return None
        if delay is None:
            return None
        delay = float(delay)
        if not math.isfinite(delay) or delay < 0:
            return None
        return delay

    async def _get_parser(self, scheme: str, netloc: str) -> RobotFileParser:
        key = _host_key(netloc)
        entry = self._entries.get(key)
        if entry is not None and self._clock() < entry.expires_at:
            return entry.parser
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            # 等锁期间可能已有其他协程完成刷新
            entry = self._entries.get(key)
            if entry is not None and self._clock() < entry.expires_at:
                return entry.parser
            parser, ok = await self._fetch(scheme, netloc)
            ttl = self._ttl if ok else self._error_ttl
            self._entries[key] = _Entry(parser, self._clock() + ttl)
            return parser

    async def _fetch(self, scheme: str, netloc: str) -> tuple[RobotFileParser, bool]:
        """获取并解析 robots.txt，返回 (解析器, 是否成功获取)。"""
        parser = RobotFileParser()
        robots_url = f"{scheme}://{netloc}/robots.txt"
        try:
            async with asyncio.timeout(self._timeout):
                response = await self._client.get(
                    robots_url,
                    headers={"User-Agent": self._user_agent},
                    timeout=self._timeout,
                    follow_redirects=True,
                )
        except Exception:  # 网络错误、超时、重定向过多等：保守处理为全部禁止
            parser.disallow_all = True
            return parser, False

        status = response.status_code
        if 200 <= status < 300:
            text = response.content[:MAX_ROBOTS_BYTES].decode("utf-8", errors="replace")
            parser.parse(text.splitlines())
            # robotparser 在 last_checked 为 0 时 can_fetch / crawl_delay 一律视为不可用
            parser.modified()
            return parser, True
        if 400 <= status < 500:
            parser.allow_all = True
            return parser, True
        # 5xx 以及无法进一步处理的 1xx/3xx
        parser.disallow_all = True
        return parser, False
