"""通用官方文档站适配器（首次构建 5 个入口站点使用）。

- ``fetch`` 委托给 ``Crawler``（robots / 限速 / 超时 / 大小限制都在 Crawler 内）。
- ``discover`` 返回空列表：首次构建从入口 URL 出发沿页面链接广度抓取，不使用候选发现。
- ``extract_links(html, base_url)``：抽取 ``<a href>``，相对链接解析为绝对 URL，去掉 ``mailto:`` /
  ``javascript:`` / 纯片段链接以及非 http(s) 链接，保持出现顺序并去重，返回原始绝对 URL；
  规范化与过滤由调用方 ``normalize_url`` + ``accept_link`` 完成。
- ``requires_browser`` 为 Playwright 兜底的扩展点：某站点为纯前端渲染导致正文为空时，由配置 / 子类置为
  True 并覆盖 ``fetch``（本任务不实现浏览器渲染）。
- 正文选择器默认只列出 VitePress（``.vp-doc``）与 Docusaurus（``.theme-doc-markdown``）的正文容器，
  未命中的选择器会被 ``parse_html`` 跳过并回退到通用定位；可通过构造参数覆盖。
"""

from __future__ import annotations

from collections.abc import Sequence
from urllib.parse import urljoin, urlsplit

import lxml.html

from app.crawl.adapters.base import AdapterBase, RawPage
from app.crawl.crawler import Crawler

DEFAULT_DOC_SELECTORS: tuple[str, ...] = (".vp-doc", ".theme-doc-markdown")

_SKIPPED_SCHEMES = ("mailto:", "javascript:", "tel:", "data:")


def extract_links(html: str | bytes, base_url: str) -> list[str]:
    """抽取页面中的链接，返回去重后的绝对 URL 列表（保持文档顺序）。"""
    try:
        root = lxml.html.document_fromstring(html)
    except ValueError:
        # 带编码声明的 str 无法直接解析：转为 UTF-8 字节重试
        if isinstance(html, str):
            try:
                root = lxml.html.document_fromstring(html.encode("utf-8"))
            except Exception:  # noqa: BLE001
                return []
        else:
            return []
    except Exception:  # noqa: BLE001 - 空文档或无法解析
        return []

    base = base_url
    base_el = root.find(".//base[@href]")
    if base_el is not None:
        base = urljoin(base_url, base_el.get("href", "").strip())

    seen: set[str] = set()
    links: list[str] = []
    for a in root.iter("a"):
        href = (a.get("href") or "").strip()
        if not href or href.startswith("#") or href.lower().startswith(_SKIPPED_SCHEMES):
            continue
        try:
            absolute = urljoin(base, href)
            scheme = urlsplit(absolute).scheme.lower()
        except ValueError:
            continue
        if scheme not in ("http", "https") or absolute in seen:
            continue
        seen.add(absolute)
        links.append(absolute)
    return links


class DocsSiteAdapter(AdapterBase):
    """官方文档站通用适配器。"""

    def __init__(
        self,
        crawler: Crawler,
        site_key: str = "docs",
        *,
        main_selectors: Sequence[str] = DEFAULT_DOC_SELECTORS,
        requires_browser: bool = False,
    ) -> None:
        self._crawler = crawler
        self.site_key = site_key
        self.requires_browser = requires_browser
        self._main_selectors = list(main_selectors)

    async def fetch(self, url: str) -> RawPage:
        return await self._crawler.fetch(url)

    def main_node_selectors(self) -> list[str]:
        return list(self._main_selectors)

    def extract_links(self, html: str | bytes, base_url: str) -> list[str]:
        return extract_links(html, base_url)
