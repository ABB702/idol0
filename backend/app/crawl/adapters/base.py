"""站点适配器协议与抓取相关的数据类型（需求 12.5、14.10、22.14）。

- ``SourceAdapter``：站点适配器协议（候选发现、抓取、正文 / 作者选择器、官方认证判断）。
  ``main_node_selectors()`` / ``author_selectors()`` 的返回值可直接传给
  ``app.content.parser.parse_html`` 的同名参数（CSS 选择器列表，按顺序尝试）。
- ``Candidate``：每日更新的候选文章；``RawPage``：抓取到的原始页面（字节 + 响应头 + 最终 URL + 状态码）。
- ``FetchError``：抓取失败异常，携带可识别的错误类别 ``FetchErrorKind``，不吞掉任何失败。
- ``CrawlMode`` 与 ``FetchError.discard_category``：robots 禁止在首次构建记为 "robots 禁止"，
  每日更新计入 "抓取失败"（需求 12.5、14.10）；其余错误在两种模式下都计入 "抓取失败"。
- ``AdapterBase``：适配器的默认实现（无作者选择器、不依赖浏览器、无官方认证），
  具体适配器按需覆盖。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

ROBOTS_DENIED_LABEL = "robots 禁止"
"""首次构建中被 robots.txt 禁止的 URL 的记录类别（需求 12.5）。"""

FETCH_FAILED_LABEL = "抓取失败"
"""丢弃原因类别之一（需求 14.10、22.14）。"""


class CrawlMode(str, Enum):
    """抓取场景：决定 robots 禁止的计数类别。"""

    INITIAL_BUILD = "initial_build"
    DAILY_UPDATE = "daily_update"


class FetchErrorKind(str, Enum):
    """抓取错误类别；``value`` 为失败原因中展示的中文名称。"""

    ROBOTS_DENIED = "robots 禁止"
    INVALID_URL = "URL 不合法"
    TIMEOUT = "请求超时"
    NETWORK_ERROR = "网络错误"
    HTTP_STATUS = "HTTP 状态错误"
    UNSUPPORTED_CONTENT_TYPE = "内容类型不受支持"
    TOO_LARGE = "响应体过大"
    TOO_MANY_REDIRECTS = "重定向次数过多"


class FetchError(Exception):
    """抓取失败。

    - ``kind``：错误类别；
    - ``url``：失败的 URL（重定向过程中失败时为发生失败的那一跳的 URL）；
    - ``detail``：补充说明；
    - ``status_code``：仅 ``HTTP_STATUS`` 类别有值。
    """

    def __init__(
        self,
        kind: FetchErrorKind,
        url: str,
        detail: str = "",
        status_code: int | None = None,
    ) -> None:
        self.kind = kind
        self.url = url
        self.detail = detail
        self.status_code = status_code
        super().__init__(self.reason)

    @property
    def reason(self) -> str:
        """失败原因文本（写入失败记录 / 执行轨迹）。"""
        text = self.kind.value
        if self.kind is FetchErrorKind.HTTP_STATUS and self.status_code is not None:
            text = f"{text}（{self.status_code}）"
        if self.detail:
            text = f"{text}：{self.detail}"
        return text

    def discard_category(self, mode: CrawlMode) -> str:
        """该失败应记入的丢弃 / 失败类别。

        robots 禁止：首次构建为 "robots 禁止"，每日更新为 "抓取失败"；其余一律 "抓取失败"。
        """
        if self.kind is FetchErrorKind.ROBOTS_DENIED and mode is CrawlMode.INITIAL_BUILD:
            return ROBOTS_DENIED_LABEL
        return FETCH_FAILED_LABEL


@dataclass(frozen=True, slots=True)
class Candidate:
    """每日更新的候选文章。

    ``account_token`` / ``author`` 等为适配器提供的提示（头条指定账号的 token、社区站作者名），
    其余站点特有信息放在 ``extra``。
    """

    url: str
    title: str
    site_key: str
    account_token: str | None = None
    author: str | None = None
    published_at: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RawPage:
    """抓取到的原始页面。

    - ``url``：请求的 URL；``final_url``：跟随重定向后的最终 URL；
    - ``status_code``：最终响应状态码（成功抓取时为 2xx）；
    - ``headers``：最终响应头（键为小写）；``content``：响应体字节（已解压）。
    """

    url: str
    final_url: str
    status_code: int
    headers: Mapping[str, str]
    content: bytes
    fetched_at: float = 0.0


@runtime_checkable
class SourceAdapter(Protocol):
    """站点适配器协议。"""

    site_key: str
    requires_browser: bool
    """True 表示该站点需要浏览器渲染（Playwright 兜底的扩展点，本协议只预留标志）。"""

    async def discover(self, topic: str, keywords: list[str], limit: int) -> list[Candidate]:
        """发现某主题的候选文章，最多 ``limit`` 篇。"""
        ...

    async def fetch(self, url: str) -> RawPage:
        """抓取页面；失败抛出 ``FetchError``。"""
        ...

    def main_node_selectors(self) -> list[str]:
        """正文节点的 CSS 选择器（按顺序尝试），传给 ``parse_html``。"""
        ...

    def author_selectors(self) -> list[str]:
        """作者节点的 CSS 选择器（可为空），传给 ``parse_html``。"""
        ...

    def author_is_official(self, meta: Mapping[str, Any]) -> bool:
        """社区站：作者是否带官方认证标识。"""
        ...


class AdapterBase:
    """适配器默认实现：具体适配器继承后覆盖 ``site_key`` 与所需方法。"""

    site_key: str = ""
    requires_browser: bool = False

    async def discover(self, topic: str, keywords: list[str], limit: int) -> list[Candidate]:
        return []

    async def fetch(self, url: str) -> RawPage:
        raise NotImplementedError

    def main_node_selectors(self) -> list[str]:
        return []

    def author_selectors(self) -> list[str]:
        return []

    def author_is_official(self, meta: Mapping[str, Any]) -> bool:
        return False
