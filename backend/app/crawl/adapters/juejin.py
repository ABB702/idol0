"""掘金（juejin.cn）适配器（需求 14.1、14.3、15.1；设计 5.1；风险 R6）。

**真实站点核实结论**（用脚本实际访问，仅少量请求、遵守 1 秒间隔）：

- ``juejin.cn/robots.txt`` 只禁止 ``/search``、``/s/``、``/user/settings``、``/zhuanlan`` 等路径，``/post/<id>`` 允许；
  ``api.juejin.cn/robots.txt`` 返回 404（按 RFC 9309 视为无限制）。站点页面是 Nuxt SSR，``/post/<id>`` 返回的
  HTML **已包含完整正文**，不需要浏览器渲染。
- **候选来源**：公开列表接口
  ``POST https://api.juejin.cn/recommend_api/v1/article/recommend_cate_feed``，请求体
  ``{"id_type": 2, "sort_type": 200, "cate_id": <分类 ID>, "cursor": "0", "limit": 20}``（``sort_type`` 200 为最新，
  3 为热门），响应 ``{"err_no": 0, "err_msg": "success", "data": [...], "cursor": "<下一页游标>", "has_more": true}``。
  实测分类 ID：前端 ``6809637767543259144``、后端 ``6809637769959178254``、人工智能 ``6809637773935378440``；
  每次最多 20 条，用返回的 ``cursor`` 翻页。条目关键字段：

  - ``article_id`` 与 ``article_info{title, brief_content, ctime(秒级时间戳字符串), link_url, original_type, content}``
    （列表里的 ``content`` 恒为空串，``brief_content`` 约 100 字摘要）；
  - ``author_user_info{user_id, user_name, company, job_title}``、``tags[{tag_name}]``、``category``；
  - ``org``：个人作者只有 ``{"is_followed": false}``；实测 180 条里有 1 条多出 ``org_info``（企业 / 机构账号）。

  文章 URL 为 ``https://juejin.cn/post/<article_id>``。接口 ``content_api/v1/article/detail`` 直接 POST
  ``{"article_id": ...}`` 返回"参数错误"（缺少站点前端附带的参数），``content_api/v1/article/query_list`` 带分类参数返回空，
  因此**正文不走接口，改抓 SSR 文章页**；站内搜索（``/search``）被 robots 禁止，未使用。
- **文章页正文**（影响 ``fetch`` / ``main_node_selectors``）：``<h1 class="article-title">`` 为标题；
  ``#article-root[itemprop=articleBody] > div.article-viewer.markdown-body`` 为正文（其内含两个 ``<style>``，
  解析器会跳过）；作者在 ``.author-name``；发布时间在 ``<time datetime>``，页面还带 ``schema.org`` 的
  ``BlogPosting`` JSON-LD（``datePublished`` / ``author.name``）。
- **作者官方认证**（影响 ``author_is_official``）：个人作者的 ``author_user_info.identity`` / ``user_priv_info`` /
  ``is_vip`` 实测全为 0 / False，没有"官方"含义；唯一可识别的机构标识是条目 ``org.org_info`` 非空（企业号 / 机构号）。
  因此 ``extract_author_meta`` 把 ``org.org_info`` 非空视为官方认证。

**局限**：

- 列表接口不是官方承诺的稳定接口，字段 / 参数 / 限流可能变化；结构不符时 ``discover`` 返回空列表，失败原因记入
  ``last_errors``（调用方计"抓取失败"），不影响其他站点。
- 能核实的 ``org_info`` 样本只有 1 条（会话内没能再次采到），其内部字段（``org_type`` 等）未核实，故只判断"非空"；
  无法识别的官方账号返回 False，由 Content_Filter 的 ``official_account_hint`` 与文章类型判断兜底。
- 接口只按分类取最新文章，主题判断靠"标题 + 摘要 + 标签名"关键词子串匹配（英文按单词边界），不做语义分类；
  每个分类最多翻 ``MAX_PAGES`` 页。
- 主题到分类的映射是近似的：ai → 人工智能；前端 → 前端；java后端 → 后端；音视频 → 前端 + 后端（掘金没有独立的音视频分类）。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from app.crawl.adapters.base import AdapterBase, Candidate, FetchError, FetchErrorKind, RawPage
from app.crawl.adapters.meituan import keyword_match, resolve_keywords
from app.crawl.crawler import Crawler
from app.crawl.whitelist import is_whitelisted

logger = logging.getLogger(__name__)

SITE_KEY = "juejin.cn"
FEED_URL = "https://api.juejin.cn/recommend_api/v1/article/recommend_cate_feed"
ARTICLE_URL_TEMPLATE = "https://juejin.cn/post/{article_id}"

CATEGORY_FRONTEND = "6809637767543259144"
CATEGORY_BACKEND = "6809637769959178254"
CATEGORY_AI = "6809637773935378440"
TOPIC_CATEGORIES: dict[str, tuple[str, ...]] = {
    "ai": (CATEGORY_AI,),
    "前端": (CATEGORY_FRONTEND,),
    "java后端": (CATEGORY_BACKEND,),
    "音视频": (CATEGORY_FRONTEND, CATEGORY_BACKEND),
}

PAGE_SIZE = 20
MAX_PAGES = 5
"""每个分类最多翻页数（每页一次请求，受限速约束）。"""

MAIN_NODE_SELECTORS: tuple[str, ...] = (
    "#article-root .article-viewer",
    ".article-viewer.markdown-body",
    "#article-root",
)
AUTHOR_SELECTORS: tuple[str, ...] = (".author-name .name", ".author-name")

_API_HEADERS = {
    "Content-Type": "application/json",
    "Origin": "https://juejin.cn",
    "Referer": "https://juejin.cn/",
}


# ---------------------------------------------------------------- 列表接口解析


def _iso_from_epoch(value: Any) -> str | None:
    try:
        return datetime.fromtimestamp(int(value), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def extract_author_meta(item: Mapping[str, Any]) -> dict[str, Any]:
    """从列表条目提取作者信息与官方认证标识；缺失字段按 False / None 处理，不抛异常。

    返回键：``author``、``author_uid``、``company``、``job_title``、``is_org``（``org.org_info`` 非空）。
    """
    info = item.get("author_user_info") if isinstance(item.get("author_user_info"), dict) else {}
    org = item.get("org") if isinstance(item.get("org"), dict) else {}
    org_info = org.get("org_info")
    return {
        "author": info.get("user_name") if isinstance(info.get("user_name"), str) else None,
        "author_uid": info.get("user_id"),
        "company": info.get("company"),
        "job_title": info.get("job_title"),
        "is_org": bool(org_info) and isinstance(org_info, (dict, list)),
    }


def parse_feed(payload: object) -> tuple[list[dict[str, Any]], str | None, bool]:
    """解析列表接口响应，返回 (文章条目, 下一页游标, 是否还有更多)。

    ``err_no != 0``、非对象响应或 ``data`` 不是列表时抛出 ``ValueError``（调用方计"抓取失败"）。
    条目缺少 ``article_id`` / 标题，或 ``article_id`` 不是纯数字时跳过；按 ``article_id`` 去重。
    条目字段：``url``、``title``、``summary``、``tags``、``author``、``author_uid``、``published_at``、
    ``author_meta``。
    """
    if not isinstance(payload, dict):
        raise ValueError("响应不是 JSON 对象")
    err_no = payload.get("err_no")
    if err_no != 0:
        raise ValueError(f"接口返回 err_no={err_no!r} {payload.get('err_msg')!r}")
    data = payload.get("data")
    if not isinstance(data, list):
        raise ValueError("data 不是列表")

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in data:
        if not isinstance(item, dict):
            continue
        article_id = item.get("article_id")
        article = item.get("article_info") if isinstance(item.get("article_info"), dict) else {}
        title = article.get("title")
        if not isinstance(article_id, str) or not article_id.isdigit() or article_id in seen:
            continue
        if not isinstance(title, str) or not title.strip():
            continue
        seen.add(article_id)
        tags = [
            t["tag_name"].strip()
            for t in (item.get("tags") or [])
            if isinstance(t, dict) and isinstance(t.get("tag_name"), str) and t["tag_name"].strip()
        ]
        meta = extract_author_meta(item)
        out.append(
            {
                "url": ARTICLE_URL_TEMPLATE.format(article_id=article_id),
                "title": " ".join(title.split()),
                "summary": " ".join(str(article.get("brief_content") or "").split()),
                "tags": tags,
                "author": meta["author"].strip() if meta["author"] and meta["author"].strip() else None,
                "author_uid": meta["author_uid"],
                "published_at": _iso_from_epoch(article.get("ctime")),
                "author_meta": meta,
            }
        )
    cursor = payload.get("cursor")
    next_cursor = cursor if isinstance(cursor, str) and cursor else None
    return out, next_cursor, payload.get("has_more") is True


# ---------------------------------------------------------------- 适配器


class JuejinAdapter(AdapterBase):
    """掘金适配器：候选来自公开列表接口，正文抓 SSR 文章页。"""

    site_key = SITE_KEY
    requires_browser = False

    def __init__(
        self,
        crawler: Crawler,
        *,
        feed_url: str = FEED_URL,
        max_pages: int = MAX_PAGES,
        page_size: int = PAGE_SIZE,
    ) -> None:
        self._crawler = crawler
        self._feed_url = feed_url
        self._max_pages = max_pages
        self._page_size = page_size
        self.last_errors: list[FetchError] = []
        """最近一次 ``discover`` 中发生的接口 / 抓取失败（供调用方记入"抓取失败"）。"""

    async def fetch(self, url: str) -> RawPage:
        return await self._crawler.fetch(url)

    async def discover(self, topic: str, keywords: list[str], limit: int) -> list[Candidate]:
        self.last_errors = []
        if limit <= 0:
            return []
        categories = TOPIC_CATEGORIES.get(topic)
        if not categories:
            return []
        kws = resolve_keywords(topic, keywords)
        out: list[Candidate] = []
        seen: set[str] = set()
        for cate_id in categories:
            cursor = "0"
            for _ in range(self._max_pages):
                try:
                    payload = await self._crawler.post_json(
                        self._feed_url,
                        {
                            "id_type": 2,
                            "sort_type": 200,
                            "cate_id": cate_id,
                            "cursor": cursor,
                            "limit": self._page_size,
                        },
                        headers=_API_HEADERS,
                    )
                    items, next_cursor, has_more = parse_feed(payload)
                except FetchError as exc:
                    self.last_errors.append(exc)
                    logger.warning("掘金列表接口失败：%s", exc.reason)
                    break
                except ValueError as exc:
                    self.last_errors.append(
                        FetchError(FetchErrorKind.UNSUPPORTED_CONTENT_TYPE, self._feed_url, str(exc))
                    )
                    logger.warning("掘金列表接口响应结构异常：%s", exc)
                    break
                for item in items:
                    url = item["url"]
                    if url in seen or not is_whitelisted(url):
                        continue
                    if not keyword_match(" ".join([item["title"], item["summary"], *item["tags"]]), kws):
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
                                "author_meta": item["author_meta"],
                                "topic": topic,
                            },
                        )
                    )
                    if len(out) >= limit:
                        return out
                if not has_more or next_cursor is None or next_cursor == cursor:
                    break
                cursor = next_cursor
        return out

    def main_node_selectors(self) -> list[str]:
        return list(MAIN_NODE_SELECTORS)

    def author_selectors(self) -> list[str]:
        return list(AUTHOR_SELECTORS)

    def author_is_official(self, meta: Mapping[str, Any]) -> bool:
        """条目带机构账号标识（``org.org_info`` 非空，即 ``is_org``）视为官方认证；缺失字段按 False 处理。"""
        return bool(meta.get("is_org"))
