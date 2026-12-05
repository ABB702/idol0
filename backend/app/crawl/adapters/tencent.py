"""腾讯云开发者社区（cloud.tencent.com/developer）适配器（需求 14.1、14.3、15.1；设计 5.1；风险 R6）。

**真实站点核实结论**（用脚本实际访问，仅少量请求、遵守 1 秒间隔）：

- 站点是 Next.js，所有页面返回 SSR HTML，并带 ``<script id="__NEXT_DATA__">`` JSON。``robots.txt`` 禁止
  ``/developer/search``、``/developer/api/search/``、带 ``?page=`` / ``?type=`` / ``?from=`` 等查询串的 URL，
  因此**不能使用站内搜索与分页**，只使用无查询串的页面。
- **候选来源**（均无查询串，robots 允许）：

  - ``/developer``（首页）：``props.pageProps.ssrArticleData.list``，10 篇；
  - ``/developer/column``（文章栏目）：``props.pageProps.fallback`` 中键含 ``article-list`` 的条目，20 篇。

  条目字段：``articleId``、``title``、``summary``、``createTime``（秒级时间戳）、``author{nickname, uid}``、
  ``tags[{tagName}]``。文章 URL 为 ``https://cloud.tencent.com/developer/article/<articleId>``。首页 HTML 中的
  ``<a href>`` 只有部分文章（轮播等），不如 JSON 完整，故以 JSON 为准；JSON 缺失 / 结构变化时返回空列表。
  标签页 ``/developer/tag/<id>`` 的 HTML 带有 18 篇文章，但标签 ID 与主题关键词没有稳定的对应关系，未使用。
- **文章页正文**（影响 ``fetch``）：2025 年后发布的文章 ``contentType`` 为 ``markdown``，SSR 的正文容器
  ``div.mod-content__markdown > div.rno-markdown3`` 是**空的**（只有 ``<!--$-->`` 占位注释，由前端渲染），
  完整 Markdown 在 ``__NEXT_DATA__`` 的 ``fallback["#url:\\"/api/article/detail\\"..."].articleInfo.content``。
  较旧文章（``contentType`` 缺失）的正文已在 ``div.mod-content__markdown > div.rno-markdown`` 里。因此 ``fetch``
  在容器为空时，用 ``markdown-it-py`` 把页面自带的 Markdown（原始 HTML 一律转义）渲染后写入该容器，并把
  ``<title>`` 改为文章标题、补充作者与发布时间 ``<meta>``；这些都来自同一页面的真实数据，不是推测。任何一步失败
  都原样返回抓取到的页面，由后续"正文过短"流程按"解析失败"处理。
- **作者官方认证**（影响 ``author_is_official``）：详情 JSON 的 ``authorInfo`` / ``authorType`` / ``isTencent`` 中
  只有以下可靠标识：``isTencent``（腾讯官方）与 ``authorType.isInternalAuthor``（腾讯内部作者，页面 meta
  ``authorType`` 含 ``I``）。``authorInfo.isProfessionVerified`` 是**个人职业认证**，不是企业 / 机构官方认证，
  不视为官方。

**局限**：

- 腾讯云上其他企业号（例如以公司名运营的技术号）在页面数据中没有可识别的"企业认证"字段，``author_is_official``
  对其返回 ``False``；这类文章仍会由 Content_Filter 的 ``official_account_hint`` 与文章类型判断兜底。
- 每次 ``discover`` 最多得到首页 + 栏目页约 30 篇去重后的候选，关键词过滤后可能更少；无法翻页。
- 关键词过滤是对"标题 + 摘要 + 标签名"的子串匹配（英文关键词按单词边界），不做语义分类。
- 站点结构变化时：列表解析失败返回空列表（失败原因记入 ``last_errors``），正文渲染失败则原样返回页面。

``extract_author_meta`` 返回的映射可直接作为 ``author_is_official(meta)`` 的入参。
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

import lxml.html
from markdown_it import MarkdownIt

from app.crawl.adapters.base import AdapterBase, Candidate, FetchError, RawPage
from app.crawl.adapters.meituan import keyword_match, resolve_keywords
from app.crawl.crawler import Crawler
from app.crawl.whitelist import is_whitelisted

logger = logging.getLogger(__name__)

SITE_KEY = "cloud.tencent.com/developer"
HOME_URL = "https://cloud.tencent.com/developer"
COLUMN_URL = "https://cloud.tencent.com/developer/column"
LIST_URLS: tuple[str, ...] = (HOME_URL, COLUMN_URL)
ARTICLE_URL_TEMPLATE = "https://cloud.tencent.com/developer/article/{article_id}"

MAIN_NODE_SELECTORS: tuple[str, ...] = (
    ".mod-content__markdown",
    ".rno-markdown",
    ".mod-content",
)
AUTHOR_SELECTORS: tuple[str, ...] = (".mod-article-source__name span",)

_EMPTY_CONTAINER_SELECTORS = (
    ".mod-content__markdown .cdc-article-editor__container",
    ".mod-content__markdown .rno-markdown3",
    ".mod-content__markdown",
)


# ---------------------------------------------------------------- __NEXT_DATA__


def _load_next_data(html: bytes | str) -> tuple[Any, dict[str, Any]] | None:
    """返回 (HTML 根节点, __NEXT_DATA__ 的 pageProps)；缺失 / 解析失败返回 None。"""
    try:
        root = lxml.html.document_fromstring(html)
        for script in root.iter("script"):
            if script.get("id") == "__NEXT_DATA__":
                props = json.loads(script.text or "")["props"]["pageProps"]
                if isinstance(props, dict):
                    return root, props
                return None
    except Exception:  # noqa: BLE001 - 结构变化 / 非 JSON
        return None
    return None


def _iso_from_epoch(value: Any) -> str | None:
    try:
        return datetime.fromtimestamp(int(value), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _list_of(value: Any) -> list[Any]:
    """``fallback`` 里的列表值可能是 ``[{"list": [...]}, ...]``（分页缓存）或 ``{"list": [...]}``。"""
    pages = value if isinstance(value, list) else [value]
    out: list[Any] = []
    for page in pages:
        if isinstance(page, dict) and isinstance(page.get("list"), list):
            out.extend(page["list"])
    return out


def parse_listing(html: bytes | str) -> list[dict[str, Any]]:
    """解析首页 / 栏目页 SSR JSON 中的文章列表，按出现顺序去重；无法解析时返回空列表，不抛异常。

    条目字段：``url``、``title``、``summary``、``tags``（名称列表）、``author``、``author_uid``、``published_at``。
    """
    loaded = _load_next_data(html)
    if loaded is None:
        return []
    _root, props = loaded

    raw_items: list[Any] = []
    ssr = props.get("ssrArticleData")
    if isinstance(ssr, dict) and isinstance(ssr.get("list"), list):
        raw_items.extend(ssr["list"])
    fallback = props.get("fallback")
    if isinstance(fallback, dict):
        for key, value in fallback.items():
            if "article-list" in str(key):
                raw_items.extend(_list_of(value))

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        article_id = item.get("articleId")
        title = item.get("title")
        if not isinstance(article_id, int) or isinstance(article_id, bool) or article_id <= 0:
            continue
        if not isinstance(title, str) or not title.strip():
            continue
        url = ARTICLE_URL_TEMPLATE.format(article_id=article_id)
        if url in seen:
            continue
        seen.add(url)
        author = item.get("author") if isinstance(item.get("author"), dict) else {}
        tags = [
            t["tagName"].strip()
            for t in (item.get("tags") or [])
            if isinstance(t, dict) and isinstance(t.get("tagName"), str) and t["tagName"].strip()
        ]
        nickname = author.get("nickname")
        out.append(
            {
                "url": url,
                "title": " ".join(title.split()),
                "summary": " ".join(str(item.get("summary") or "").split()),
                "tags": tags,
                "author": nickname.strip() if isinstance(nickname, str) and nickname.strip() else None,
                "author_uid": author.get("uid"),
                "published_at": _iso_from_epoch(item.get("createTime")),
            }
        )
    return out


def _article_detail(props: Mapping[str, Any]) -> Mapping[str, Any] | None:
    fallback = props.get("fallback")
    if not isinstance(fallback, dict):
        return None
    for key, value in fallback.items():
        if "/api/article/detail" in str(key) and isinstance(value, dict):
            return value
    return None


def extract_author_meta(html: bytes | str) -> dict[str, Any]:
    """从文章页 SSR 数据提取作者信息与官方认证标识；缺失字段按 False / None 处理，不抛异常。

    返回键：``author``、``author_uid``、``company``、``is_tencent``、``is_internal_author``、
    ``is_profession_verified``（个人职业认证，不计入官方）、``author_type``（页面 meta ``authorType``）。
    """
    loaded = _load_next_data(html)
    detail = _article_detail(loaded[1]) if loaded else None
    if detail is None:
        return {
            "author": None,
            "author_uid": None,
            "company": None,
            "is_tencent": False,
            "is_internal_author": False,
            "is_profession_verified": False,
            "author_type": None,
        }
    info = detail.get("authorInfo") if isinstance(detail.get("authorInfo"), dict) else {}
    atype = detail.get("authorType") if isinstance(detail.get("authorType"), dict) else {}
    page_meta = loaded[1].get("meta") if loaded and isinstance(loaded[1].get("meta"), dict) else {}
    return {
        "author": info.get("nickname"),
        "author_uid": info.get("uid"),
        "company": info.get("company"),
        "is_tencent": detail.get("isTencent") is True,
        "is_internal_author": bool(atype.get("isInternalAuthor")),
        "is_profession_verified": bool(info.get("isProfessionVerified")),
        "author_type": page_meta.get("authorType"),
    }


# ---------------------------------------------------------------- 文章页正文补全

_MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])


def _set_meta(head: Any, attr: str, name: str, content: str) -> None:
    for old in [m for m in head.iter("meta") if (m.get(attr) or "").lower() == name]:
        old.getparent().remove(old)
    meta = lxml.html.Element("meta")
    meta.set(attr, name)
    meta.set("content", content)
    head.append(meta)


def render_article_html(html: bytes | str) -> bytes | None:
    """把页面自带的 Markdown 正文渲染进空的 SSR 正文容器；无需 / 无法补全时返回 None。"""
    loaded = _load_next_data(html)
    if loaded is None:
        return None
    root, props = loaded
    detail = _article_detail(props)
    info = detail.get("articleInfo") if detail else None
    if not isinstance(info, dict):
        return None

    container = None
    for selector in _EMPTY_CONTAINER_SELECTORS:
        found = root.cssselect(selector)
        if found:
            container = found[0]
            break
    if container is None or container.text_content().strip():
        return None  # 没有容器，或 SSR 已含正文（旧文章）

    markdown = info.get("content")
    if info.get("contentType") != "markdown" or not isinstance(markdown, str) or not markdown.strip():
        return None
    fragment = lxml.html.fragment_fromstring(_MARKDOWN.render(markdown), create_parent="div")
    container.text = (container.text or "") + (fragment.text or "")
    for child in list(fragment):
        container.append(child)

    head = root.find("head")
    if head is not None:
        title = info.get("title")
        if isinstance(title, str) and title.strip():
            title_el = head.find("title")
            if title_el is None:
                title_el = lxml.html.Element("title")
                head.append(title_el)
            title_el.text = " ".join(title.split())
        author = (detail.get("authorInfo") or {}).get("nickname") if detail else None
        if isinstance(author, str) and author.strip():
            _set_meta(head, "name", "author", author.strip())
        published = _iso_from_epoch(info.get("createTime"))
        if published:
            _set_meta(head, "property", "article:published_time", published)
    return lxml.html.tostring(root, encoding="utf-8", doctype="<!DOCTYPE html>")


def enrich_page(page: RawPage) -> RawPage:
    """``render_article_html`` 的 RawPage 包装；任何异常都原样返回页面。"""
    try:
        rendered = render_article_html(page.content)
    except Exception:  # noqa: BLE001 - 补全失败不影响抓取结果
        logger.warning("腾讯云文章正文补全失败：%s", page.final_url, exc_info=True)
        return page
    if rendered is None:
        return page
    headers = {
        k: v for k, v in page.headers.items() if k not in ("content-length", "content-encoding")
    }
    headers["content-type"] = "text/html; charset=utf-8"
    return dataclasses.replace(page, headers=headers, content=rendered)


# ---------------------------------------------------------------- 适配器


class TencentAdapter(AdapterBase):
    """腾讯云开发者社区适配器。"""

    site_key = SITE_KEY
    requires_browser = False

    def __init__(self, crawler: Crawler, *, list_urls: tuple[str, ...] = LIST_URLS) -> None:
        self._crawler = crawler
        self._list_urls = list_urls
        self.last_errors: list[FetchError] = []
        """最近一次 ``discover`` 中发生的抓取失败（供调用方记入"抓取失败"）。"""

    async def fetch(self, url: str) -> RawPage:
        """抓取页面；文章页的空正文容器会用页面自带的 Markdown 补全（见模块文档字符串）。"""
        page = await self._crawler.fetch(url)
        return enrich_page(page)

    async def discover(self, topic: str, keywords: list[str], limit: int) -> list[Candidate]:
        self.last_errors = []
        if limit <= 0:
            return []
        kws = resolve_keywords(topic, keywords)
        out: list[Candidate] = []
        seen: set[str] = set()
        for list_url in self._list_urls:
            try:
                page = await self._crawler.fetch(list_url)
            except FetchError as exc:
                self.last_errors.append(exc)
                logger.warning("腾讯云开发者社区列表抓取失败：%s %s", list_url, exc.reason)
                continue
            for item in parse_listing(page.content):
                url = item["url"]
                if url in seen or not is_whitelisted(url):
                    continue
                haystack = " ".join([item["title"], item["summary"], *item["tags"]])
                if not keyword_match(haystack, kws):
                    continue
                seen.add(url)
                out.append(
                    Candidate(
                        url=url,
                        title=item["title"],
                        site_key=SITE_KEY,
                        author=item["author"],
                        published_at=item["published_at"],
                        extra={
                            "summary": item["summary"],
                            "tags": list(item["tags"]),
                            "author_uid": item["author_uid"],
                            "topic": topic,
                        },
                    )
                )
                if len(out) >= limit:
                    return out
        return out

    def main_node_selectors(self) -> list[str]:
        return list(MAIN_NODE_SELECTORS)

    def author_selectors(self) -> list[str]:
        return list(AUTHOR_SELECTORS)

    def extract_author_meta(self, page: RawPage | bytes | str) -> dict[str, Any]:
        """文章页作者信息与官方认证标识（可直接传给 ``author_is_official``）。"""
        return extract_author_meta(page.content if isinstance(page, RawPage) else page)

    def author_is_official(self, meta: Mapping[str, Any]) -> bool:
        """腾讯官方账号（``is_tencent``）或腾讯内部作者（``is_internal_author``）视为官方认证。

        个人职业认证（``is_profession_verified``）不算；缺失字段按 False 处理。
        """
        return bool(meta.get("is_tencent")) or bool(meta.get("is_internal_author"))
