"""美团技术团队（tech.meituan.com）适配器（需求 14.1、14.3、15.7；设计 5.1；风险 R5–R7）。

**真实站点核实结论**（用脚本实际访问，仅少量请求、遵守 1 秒间隔；核实日期以抓取到的页面为准）：

- 站点由 VuePress 2 生成，页面均为服务端渲染（SSR），无需浏览器。``/robots.txt`` 返回 302 → ``/404.html``
  （即无 robots 规则，``RobotsCache`` 视为无限制）。
- **订阅源**：``/rss.xml``、``/atom.xml``、``/feed.json`` 可用（``/feed.xml`` 是 404），但都只含最新 10 篇，
  且 ``Crawler`` 只接受 ``text/html`` 类响应，本适配器因此**不使用订阅源**（也不绕开 Crawler 自行请求，
  以免绕过 robots / 限速）。
- **文章列表**：首页 ``https://tech.meituan.com/``（约 4 MB，内含全部约 660 篇文章，新到旧排序）。每篇一张卡片
  ``div.vp-post-card``，其中 ``a.post-title > h3`` 为标题（``href`` 形如 ``/2026/10/22/xxx.html``）、
  ``p.post-desc`` 为摘要、``a.tag`` 为标签。作者与日期在 SSR 中为空（由前端填充），发布日期取自 URL 路径
  ``/YYYY/MM/DD/``。轮播（``a.carousel-slide``）与推荐列表重复出现同样的文章，按 URL 去重。
- **文章页**：标题 ``h1.vp-post-title``，正文在 ``div.vp-page-content`` 下、紧随 ``div.vp-post-header`` 的无类名
  ``div`` 中；右侧目录是 ``aside.vp-right-sidebar``（不在 ``vp-page-content`` 内）。SSR 中没有作者
  （``.vp-post-department`` 为空），因此 ``author_selectors()`` 返回空列表。

**局限**：

- 首页体积随文章数增长（当前约 4.1 MB），``Crawler`` 的单页上限为 5 MiB；超限时列表抓取失败，``discover``
  返回空列表并把错误记入 ``last_errors``（后续如需要可改用分类页 / 订阅源兜底）。
- 列表卡片结构变化时退化为"链接文本 + 日期路径"的保守解析；仍然解析不出文章时返回空列表，不伪造数据。
- 美团为技术团队站，按需求 15.7 不做作者官方认证检查，``author_is_official`` 恒为 ``False``。
- 关键词过滤是对"标题 + 摘要 + 标签"的子串匹配（英文关键词按单词边界匹配），不做语义分类；
  主题归属由下游 Topic_Classifier 判定。

``TOPIC_KEYWORDS`` / ``resolve_keywords`` / ``keyword_match`` 同时被腾讯云适配器复用。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any
from urllib.parse import urljoin, urlsplit

import lxml.html

from app.crawl.adapters.base import AdapterBase, Candidate, FetchError, RawPage
from app.crawl.crawler import Crawler
from app.crawl.whitelist import is_whitelisted

logger = logging.getLogger(__name__)

SITE_KEY = "tech.meituan.com"
LIST_URL = "https://tech.meituan.com/"

MAIN_NODE_SELECTORS: tuple[str, ...] = (
    "div.vp-page-content > div:not(.vp-post-header)",
    "div.vp-page-content",
)

# 主题 → 默认关键词（requirements.md Glossary「主题配额」覆盖范围）；调用方传入的 keywords 优先
TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ai": (
        "Agent", "RAG", "向量库", "向量数据库", "向量检索", "评测", "大模型", "大语言模型", "LLM",
        "DeepSeek", "Qwen", "通义", "文心", "智谱", "Kimi", "豆包", "LongCat", "混元",
    ),
    "音视频": (
        "WebRTC", "H264", "H.264", "H265", "H.265", "HLS", "FLV", "实时流媒体", "流媒体", "音视频",
        "直播", "编解码",
    ),
    "java后端": (
        "SpringBoot", "Spring Boot", "Spring", "中间件", "后端架构", "微服务", "Java", "Kafka",
        "RocketMQ", "Dubbo",
    ),
    "前端": ("Vue", "React", "Electron", "Uniapp", "ReactNative", "React Native", "前端"),
}

_ASCII_RE = re.compile(r"^[\x00-\x7f]+$")
_DATE_PATH_RE = re.compile(r"/(\d{4})/(\d{2})/(\d{2})/")
_ARTICLE_PATH_RE = re.compile(r"^/\d{4}/\d{2}/\d{2}/[^/]+\.html$")


def resolve_keywords(topic: str, keywords: Sequence[str] | None) -> list[str]:
    """调用方传入的关键词优先（去空白与空串）；为空时回退到 ``TOPIC_KEYWORDS[topic]``，仍无则返回空列表。"""
    given = [k.strip() for k in (keywords or []) if isinstance(k, str) and k.strip()]
    if given:
        return given
    return list(TOPIC_KEYWORDS.get(topic, ()))


def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    escaped = re.escape(keyword)
    if _ASCII_RE.match(keyword):
        # 纯 ASCII 关键词按单词边界匹配（允许复数 s），避免 "RAG" 命中 "storage"
        return re.compile(rf"(?<![A-Za-z0-9]){escaped}s?(?![A-Za-z0-9])", re.IGNORECASE)
    return re.compile(escaped, re.IGNORECASE)


def keyword_match(text: str, keywords: Iterable[str]) -> bool:
    """文本是否命中任一关键词；``keywords`` 为空表示不过滤（返回 True）。"""
    kws = [k for k in keywords if k]
    if not kws:
        return True
    return any(_keyword_pattern(k).search(text) for k in kws)


def _text(el: Any) -> str:
    return " ".join("".join(el.itertext()).split())


def _date_from_path(path: str) -> str | None:
    m = _DATE_PATH_RE.search(path)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None


def parse_listing(html: bytes | str, base_url: str = LIST_URL) -> list[dict[str, Any]]:
    """解析首页文章列表，返回按出现顺序（新到旧）去重的条目；无法解析时返回空列表，不抛异常。

    条目字段：``url``（绝对 URL）、``title``、``summary``、``tags``、``published_at``（``YYYY-MM-DD`` 或 None）。
    """
    try:
        root = lxml.html.document_fromstring(html)
    except Exception:  # noqa: BLE001 - 空文档 / 无法解析
        return []

    items: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(href: str, title: str, summary: str, tags: list[str]) -> None:
        href = (href or "").strip()
        title = " ".join(title.split())
        if not href or not title:
            return
        try:
            url = urljoin(base_url, href)
            path = urlsplit(url).path
        except ValueError:
            return
        if not _ARTICLE_PATH_RE.match(path) or url in seen:
            return
        seen.add(url)
        items.append(
            {
                "url": url,
                "title": title,
                "summary": " ".join(summary.split()),
                "tags": tags,
                "published_at": _date_from_path(path),
            }
        )

    for card in root.iter("div"):
        if "vp-post-card" not in (card.get("class") or "").split():
            continue
        link = next(
            (a for a in card.iter("a") if "post-title" in (a.get("class") or "").split()), None
        )
        if link is None:
            continue
        desc = next((p for p in card.iter("p") if "post-desc" in (p.get("class") or "").split()), None)
        tags = [
            t
            for t in (_text(a) for a in card.iter("a") if "tag" in (a.get("class") or "").split())
            if t
        ]
        add(link.get("href") or "", _text(link), _text(desc) if desc is not None else "", tags)

    if items:
        return items

    # 保守兜底：卡片结构不可识别时，取"路径形如 /YYYY/MM/DD/xxx.html 且有链接文本"的 <a>
    for a in root.iter("a"):
        add(a.get("href") or "", _text(a), "", [])
    return items


class MeituanAdapter(AdapterBase):
    """美团技术团队适配器。"""

    site_key = SITE_KEY
    requires_browser = False

    def __init__(self, crawler: Crawler, *, list_url: str = LIST_URL) -> None:
        self._crawler = crawler
        self._list_url = list_url
        self.last_errors: list[FetchError] = []
        """最近一次 ``discover`` 中发生的抓取失败（供调用方记入"抓取失败"）。"""

    async def fetch(self, url: str) -> RawPage:
        return await self._crawler.fetch(url)

    async def discover(self, topic: str, keywords: list[str], limit: int) -> list[Candidate]:
        self.last_errors = []
        if limit <= 0:
            return []
        try:
            page = await self._crawler.fetch(self._list_url)
        except FetchError as exc:
            self.last_errors.append(exc)
            logger.warning("美团技术团队列表抓取失败：%s", exc.reason)
            return []

        kws = resolve_keywords(topic, keywords)
        out: list[Candidate] = []
        for item in parse_listing(page.content, page.final_url or self._list_url):
            if not is_whitelisted(item["url"]):
                continue
            haystack = " ".join([item["title"], item["summary"], *item["tags"]])
            if not keyword_match(haystack, kws):
                continue
            out.append(
                Candidate(
                    url=item["url"],
                    title=item["title"],
                    site_key=SITE_KEY,
                    published_at=item["published_at"],
                    extra={"summary": item["summary"], "tags": list(item["tags"]), "topic": topic},
                )
            )
            if len(out) >= limit:
                break
        return out

    def main_node_selectors(self) -> list[str]:
        return list(MAIN_NODE_SELECTORS)

    def author_selectors(self) -> list[str]:
        return []

    def author_is_official(self, meta: Mapping[str, Any]) -> bool:
        """技术团队站不做作者检查（需求 15.7），恒为 False。"""
        return False
