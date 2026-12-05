"""美团技术团队 / 腾讯云开发者社区适配器单元测试（httpx.MockTransport，无真实网络）。

夹具由真实页面结构裁剪而来（结构结论见两个适配器模块的文档字符串）。
"""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from app.content.document import Document, validate_document
from app.content.parser import parse_html
from app.crawl.adapters.base import FetchErrorKind, SourceAdapter
from app.crawl.adapters.meituan import (
    MeituanAdapter,
    keyword_match,
    parse_listing as parse_meituan_listing,
    resolve_keywords,
)
from app.crawl.adapters.tencent import (
    TencentAdapter,
    extract_author_meta,
    parse_listing as parse_tencent_listing,
)
from app.crawl.crawler import Crawler
from app.crawl.rate_limit import HostRateLimiter
from app.crawl.robots import RobotsCache

HTML = {"content-type": "text/html; charset=utf-8"}

# ---------------------------------------------------------------- 工具


def make_crawler(handler: Callable[[httpx.Request], httpx.Response]) -> tuple[Crawler, httpx.AsyncClient]:
    now = [0.0]

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    def transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404, text="")
        return handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    crawler = Crawler(
        client,
        robots=RobotsCache(client, clock=lambda: now[0]),
        limiter=HostRateLimiter(clock=lambda: now[0], sleep=fake_sleep),
    )
    return crawler, client


def html_response(body: str | bytes) -> httpx.Response:
    return httpx.Response(200, content=body if isinstance(body, bytes) else body.encode("utf-8"), headers=HTML)


# ---------------------------------------------------------------- 美团夹具

LONG_PARA = "这是一段用于验证正文提取的技术实践描述，包含检索增强生成与评测流程的细节。" * 6


def meituan_card(path: str, title: str, desc: str, tags: list[str], cls: str = "post-title") -> str:
    tag_html = "".join(f'<a class="tag" href="/tags.html?tag={t}">{t}</a>' for t in tags)
    return (
        f'<div class="vp-post-card"><div class="post-content">'
        f'<a href="{path}" class="{cls}"><h3>{title}</h3></a>'
        f'<p class="post-desc">{desc}</p>'
        f'<div class="post-meta"><span class="author"><svg></svg></span><span class="date"></span>'
        f'<div class="tags">{tag_html}</div></div></div>'
        f'<div class="post-image"><a href="{path}"><img alt="{title}"></a></div></div>'
    )


MEITUAN_HOME = (
    "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>美团技术团队</title></head><body>"
    "<div class='vp-home-carousel'><div class='carousel-slider'>"
    "<a href='/2026/10/22/LOOP-AutoResearch.html' class='active carousel-slide'><h3>轮播重复</h3></a>"
    "</div></div>"
    + meituan_card("/2026/10/22/LOOP-AutoResearch.html", "从 LOOP 到图探索：Agent 自进化系统", "AutoResearch 架构演进", ["大模型"])
    + meituan_card("/2026/09/10/Agent-Evaluation.html", "Agent 评测白皮书", "体系化讲解评测落地", ["Agent评测"])
    + meituan_card("/2026/08/01/Vue-Perf.html", "Vue 性能优化实践", "前端渲染耗时下降", ["前端"])
    + meituan_card("/2026/07/01/storage.html", "Storage 引擎的演进", "磁盘 storage 层改造", ["存储"])
    + meituan_card("https://evil.example.com/2026/06/01/x.html", "Agent 外站文章", "不在白名单", [])
    + meituan_card("/about.html", "Agent 关于我们", "非文章路径", [])
    + "<ul class='recommended-list'><li><a href='/2026/10/22/LOOP-AutoResearch.html'>推荐重复</a></li></ul>"
    "</body></html>"
)

MEITUAN_ARTICLE = (
    "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
    "<title>《Agent 评测白皮书》系列01：Agent 评测全览 | 美团 · 技术团队</title></head><body>"
    "<div id='app'><header class='vp-navbar'><nav><a href='/'>首页</a><a href='/history.html'>归档</a></nav></header>"
    "<main class='vp-page'><div class='vp-page-content-wrapper'>"
    "<div class='vp-page-content'><!--[-->"
    "<div class='vp-post-header'><h1 class='vp-post-title'>《Agent 评测白皮书》系列01</h1>"
    "<div class='vp-post-meta'><span class='vp-post-department'></span><span class='vp-post-date'></span></div></div>"
    f"<div><h2 id='综述'>综述</h2><p>{LONG_PARA}</p><p>{LONG_PARA}</p>"
    "<pre><code class='language-python'>def evaluate(agent):\n    return agent.run()\n</code></pre></div>"
    "<!--]--></div>"
    "<aside class='vp-right-sidebar'><ul><li>目录侧栏噪声一</li><li>目录侧栏噪声二</li></ul></aside>"
    "</div></main></div></body></html>"
)


# ---------------------------------------------------------------- 美团：解析与过滤


def test_meituan_parse_listing_dedupes_and_extracts_fields() -> None:
    items = parse_meituan_listing(MEITUAN_HOME, "https://tech.meituan.com/")
    urls = [i["url"] for i in items]
    # 轮播 / 推荐重复的 URL 只保留一次；非文章路径被忽略；外站链接此阶段保留（由白名单在 discover 中过滤）
    assert urls == [
        "https://tech.meituan.com/2026/10/22/LOOP-AutoResearch.html",
        "https://tech.meituan.com/2026/09/10/Agent-Evaluation.html",
        "https://tech.meituan.com/2026/08/01/Vue-Perf.html",
        "https://tech.meituan.com/2026/07/01/storage.html",
        "https://evil.example.com/2026/06/01/x.html",
    ]
    first = items[0]
    assert first["title"] == "从 LOOP 到图探索：Agent 自进化系统"
    assert first["summary"] == "AutoResearch 架构演进"
    assert first["tags"] == ["大模型"]
    assert first["published_at"] == "2026-10-22"


def test_meituan_parse_listing_falls_back_to_anchors_and_never_raises() -> None:
    html = "<html><body><a href='/2025/01/02/a.html'>文章 A</a><a href='/2025/01/02/b.html'></a></body></html>"
    items = parse_meituan_listing(html)
    assert [(i["url"], i["title"]) for i in items] == [("https://tech.meituan.com/2025/01/02/a.html", "文章 A")]
    for junk in (b"", b"<<<not html", "纯文本", b"\xff\xfe\x00"):
        assert parse_meituan_listing(junk) == []


def test_keyword_match_uses_word_boundaries_for_ascii() -> None:
    assert keyword_match("构建 RAG 系统", ["RAG"])
    assert keyword_match("Agents 实践", ["agent"])
    assert not keyword_match("storage engine", ["RAG"])
    assert keyword_match("向量库选型", ["向量库"])
    assert keyword_match("任意文本", [])  # 无关键词不过滤
    assert resolve_keywords("ai", ["  ", ""]) != []  # 空关键词回退到主题默认
    assert resolve_keywords("ai", ["Foo"]) == ["Foo"]
    assert resolve_keywords("不存在的主题", None) == []


async def test_meituan_discover_filters_keywords_whitelist_and_limit() -> None:
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return html_response(MEITUAN_HOME)

    crawler, client = make_crawler(handler)
    async with client:
        adapter = MeituanAdapter(crawler)
        assert isinstance(adapter, SourceAdapter)
        got = await adapter.discover("ai", ["Agent", "评测"], 10)
        assert [c.url for c in got] == [
            "https://tech.meituan.com/2026/10/22/LOOP-AutoResearch.html",
            "https://tech.meituan.com/2026/09/10/Agent-Evaluation.html",
        ]  # 外站 / 非文章路径的 "Agent" 条目被白名单与路径过滤掉
        assert got[0].site_key == "tech.meituan.com"
        assert got[0].published_at == "2026-10-22"
        assert got[0].extra["tags"] == ["大模型"]
        assert (await adapter.discover("ai", ["Agent"], 1))[0].url.endswith("LOOP-AutoResearch.html")
        assert await adapter.discover("ai", ["Agent"], 0) == []
        # keywords 为空时回退到主题默认关键词（"前端" 含 Vue）
        fe = await adapter.discover("前端", [], 10)
        assert [c.url for c in fe] == ["https://tech.meituan.com/2026/08/01/Vue-Perf.html"]
    assert set(requested) == {"https://tech.meituan.com/"}


async def test_meituan_discover_returns_empty_on_fetch_or_parse_failure() -> None:
    crawler, client = make_crawler(lambda req: httpx.Response(500))
    async with client:
        adapter = MeituanAdapter(crawler)
        assert await adapter.discover("ai", ["Agent"], 5) == []
        assert [e.kind for e in adapter.last_errors] == [FetchErrorKind.HTTP_STATUS]

    crawler, client = make_crawler(lambda req: html_response("<<<垃圾内容"))
    async with client:
        adapter = MeituanAdapter(crawler)
        assert await adapter.discover("ai", ["Agent"], 5) == []
        assert adapter.last_errors == []


async def test_meituan_selectors_parse_article_into_valid_document() -> None:
    crawler, client = make_crawler(lambda req: html_response(MEITUAN_ARTICLE))
    async with client:
        adapter = MeituanAdapter(crawler)
        page = await adapter.fetch("https://tech.meituan.com/2026/09/10/Agent-Evaluation.html")
    doc: Document = parse_html(
        page.content,
        page.headers,
        page.final_url,
        main_node_selectors=adapter.main_node_selectors(),
        author_selectors=adapter.author_selectors(),
    )
    assert validate_document(doc) == []
    text = " ".join(str(b) for b in doc.blocks)
    assert "技术实践描述" in text
    assert "目录侧栏噪声" not in text and "归档" not in text
    assert doc.meta.source_site == "tech.meituan.com"
    assert adapter.author_selectors() == []
    assert adapter.author_is_official({"is_tencent": True}) is False


# ---------------------------------------------------------------- 腾讯云夹具


def next_data_page(page_props: dict, *, head: str = "", body: str = "") -> str:
    # 与真实站点一致：JSON 内的 "</" 必须转义，否则正文里的 </script> 会提前结束脚本标签
    data = json.dumps({"props": {"pageProps": page_props}}, ensure_ascii=False).replace("</", "<\\/")
    return (
        f"<!doctype html><html><head><meta charset='utf-8'>{head}</head><body>{body}"
        f'<script id="__NEXT_DATA__" type="application/json">{data}</script></body></html>'
    )


def tc_item(article_id: int, title: str, summary: str, tags: list[str], nickname: str = "作者甲") -> dict:
    return {
        "articleId": article_id,
        "title": title,
        "summary": summary,
        "createTime": 1792716903,
        "author": {"nickname": nickname, "uid": 1000 + article_id},
        "tags": [{"tagId": i, "tagName": t} for i, t in enumerate(tags)],
    }


TC_HOME = next_data_page(
    {
        "ssrArticleData": {
            "list": [
                tc_item(101, "向量库选型：RAG 落地的四道关", "企业级 RAG", ["系统架构"]),
                tc_item(102, "Kubernetes 进阶", "API Server 原理", ["云原生"]),
                tc_item(103, "WebRTC 弱网优化", "音视频实时传输", ["音视频"]),
                {"articleId": "bad", "title": "非法 ID 被忽略"},
                {"articleId": 104, "title": "   "},
            ]
        }
    }
)

TC_COLUMN = next_data_page(
    {
        "fallback": {
            '$inf$#url:"/api/home/article-list",params:#type:"",pagesize:20,page:1,classifyId:0,,': [
                {
                    "list": [
                        tc_item(101, "向量库选型：RAG 落地的四道关", "重复条目", []),
                        tc_item(201, "大模型驱动 AIOps 实践", "Agent 方案", ["人工智能"]),
                    ]
                }
            ],
            '#url:"/api/column/get-classify-list-by-scene",params:#scene:0,,': [{"id": 1, "name": "云计算"}],
        }
    }
)

TC_MARKDOWN = (
    "## 背景\n\n"
    + ("企业级检索增强生成需要在解析、切分、召回、排序四个环节分别约束契约，才能稳定落地。" * 5)
    + "\n\n- 第一条要点\n- 第二条要点\n\n```python\ndef retrieve(query):\n    return []\n```\n\n"
    + ("评测集需要覆盖真实问题并持续回归，避免只在演示数据上表现良好。" * 5)
    + "\n\n<script>alert(1)</script>\n"
)


def tc_article(*, official: dict | None = None, ssr_body: str | None = None, markdown: str | None = TC_MARKDOWN) -> str:
    detail = {
        "articleInfo": {
            "title": "向量库选对了，RAG 还是死在 Demo",
            "contentType": "markdown",
            "content": markdown,
            "createTime": 1792716903,
        },
        "authorInfo": {"nickname": "无叶生花", "uid": 2356176, "company": "某公司", "isProfessionVerified": 1},
        "authorType": {"isInternalAuthor": 0, "isOriginalAuthor": 1},
        "isTencent": False,
    }
    if official:
        detail.update(official)
    container = ssr_body if ssr_body is not None else "<!--$--><!--/$-->"
    cls = "rno-markdown new-version" if ssr_body is not None else "cdc-article-editor__container rno-markdown3"
    body = (
        "<div class='cdc-header'><a href='/developer'>导航噪声</a></div>"
        "<div class='mod-article-content'><h1 class='title-text'>向量库选对了，RAG 还是死在 Demo</h1>"
        "<div class='mod-article-source__name'><span>无叶生花</span><div class='cdc-emblems__item'></div></div>"
        f"<div class='mod-content'><div class='mod-content__markdown'><div class='{cls}'>{container}</div></div>"
        "<div class='mod-statement'><p>原创声明：本文系作者授权腾讯云开发者社区发表</p></div></div></div>"
    )
    return next_data_page(
        {
            "meta": {"authorType": "I,O" if official else "O"},
            "fallback": {'#url:"/api/article/detail",params:#articleId:2767194,,': detail},
        },
        head="<title>向量库选对了-腾讯云开发者社区-腾讯云</title>",
        body=body,
    )


# ---------------------------------------------------------------- 腾讯云：解析与过滤


def test_tencent_parse_listing_handles_ssr_and_fallback_and_junk() -> None:
    home = parse_tencent_listing(TC_HOME)
    assert [i["url"] for i in home] == [
        "https://cloud.tencent.com/developer/article/101",
        "https://cloud.tencent.com/developer/article/102",
        "https://cloud.tencent.com/developer/article/103",
    ]
    assert home[0]["author"] == "作者甲" and home[0]["tags"] == ["系统架构"]
    assert home[0]["published_at"].startswith("2026-10-") and home[0]["published_at"].endswith("+00:00")
    column = parse_tencent_listing(TC_COLUMN)
    assert [i["url"].rsplit("/", 1)[1] for i in column] == ["101", "201"]  # 分类列表等非文章条目被忽略
    for junk in (b"", b"<<<", "<html></html>", next_data_page({}), b"\xff\xfe"):
        assert parse_tencent_listing(junk) == []


async def test_tencent_discover_merges_sources_filters_and_limits() -> None:
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        if request.url.path == "/developer/column":
            return html_response(TC_COLUMN)
        return html_response(TC_HOME)

    crawler, client = make_crawler(handler)
    async with client:
        adapter = TencentAdapter(crawler)
        assert isinstance(adapter, SourceAdapter)
        got = await adapter.discover("ai", ["RAG", "Agent"], 10)
        assert [c.url.rsplit("/", 1)[1] for c in got] == ["101", "201"]  # 跨来源去重，保持出现顺序
        assert got[0].site_key == "cloud.tencent.com/developer"
        assert got[0].author == "作者甲"
        assert got[0].extra["tags"] == ["系统架构"]
        assert len(await adapter.discover("ai", ["RAG", "Agent"], 1)) == 1
        assert await adapter.discover("ai", ["RAG"], -1) == []
        av = await adapter.discover("音视频", [], 10)  # 回退到主题默认关键词
        assert [c.url.rsplit("/", 1)[1] for c in av] == ["103"]
    assert "https://cloud.tencent.com/developer" in requested
    assert "https://cloud.tencent.com/developer/column" in requested
    assert not any("search" in u or "?" in u for u in requested)  # 不使用 robots 禁止的搜索 / 查询串


async def test_tencent_discover_survives_partial_and_total_failure() -> None:
    def partial(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/developer/column":
            return httpx.Response(503)
        return html_response(TC_HOME)

    crawler, client = make_crawler(partial)
    async with client:
        adapter = TencentAdapter(crawler)
        got = await adapter.discover("ai", ["RAG"], 5)
        assert [c.url.rsplit("/", 1)[1] for c in got] == ["101"]
        assert [e.status_code for e in adapter.last_errors] == [503]

    crawler, client = make_crawler(lambda req: html_response("<html><body>结构已变化</body></html>"))
    async with client:
        adapter = TencentAdapter(crawler)
        assert await adapter.discover("ai", ["RAG"], 5) == []


# ---------------------------------------------------------------- 腾讯云：文章页


async def fetch_and_parse(adapter_html: str) -> tuple[Document, TencentAdapter, bytes]:
    crawler, client = make_crawler(lambda req: html_response(adapter_html))
    async with client:
        adapter = TencentAdapter(crawler)
        page = await adapter.fetch("https://cloud.tencent.com/developer/article/2767194")
    doc = parse_html(
        page.content,
        page.headers,
        page.final_url,
        main_node_selectors=adapter.main_node_selectors(),
        author_selectors=adapter.author_selectors(),
    )
    return doc, adapter, page.content


async def test_tencent_markdown_article_is_rendered_and_parsed_into_valid_document() -> None:
    doc, adapter, content = await fetch_and_parse(tc_article())
    assert validate_document(doc) == []
    text = " ".join(str(b) for b in doc.blocks)
    assert "检索增强生成" in text and "retrieve" in text
    assert "导航噪声" not in text
    # Markdown 中的原始 HTML 在渲染出的正文里被转义（__NEXT_DATA__ 的 JSON 原文是惰性文本，不在此断言范围）
    assert b"&lt;script&gt;alert(1)" in content
    assert doc.meta.title == "向量库选对了，RAG 还是死在 Demo"  # <title> 被替换为文章标题
    assert doc.meta.author == "无叶生花"
    assert doc.meta.published_at is not None and doc.meta.published_at.startswith("2026-10-")
    assert doc.meta.source_site == "cloud.tencent.com"


async def test_tencent_legacy_article_with_ssr_body_is_left_untouched() -> None:
    body = "<p>" + "旧文章的正文已经在服务端渲染的页面里，不需要补全。" * 12 + "</p>"
    html = tc_article(ssr_body=body)
    crawler, client = make_crawler(lambda req: html_response(html))
    async with client:
        page = await TencentAdapter(crawler).fetch("https://cloud.tencent.com/developer/article/1100000")
    assert page.content == html.encode("utf-8")
    doc = parse_html(
        page.content,
        page.headers,
        page.final_url,
        main_node_selectors=TencentAdapter(crawler).main_node_selectors(),
    )
    assert validate_document(doc) == []


async def test_tencent_empty_markdown_or_missing_data_returns_page_unchanged() -> None:
    for html in (tc_article(markdown=""), "<html><body><div class='mod-content__markdown'></div></body></html>"):
        crawler, client = make_crawler(lambda req, h=html: html_response(h))
        async with client:
            page = await TencentAdapter(crawler).fetch("https://cloud.tencent.com/developer/article/1")
        assert page.content == html.encode("utf-8")


def test_tencent_author_official_flags() -> None:
    adapter = TencentAdapter(None)  # type: ignore[arg-type]  # 只用纯函数方法
    plain = extract_author_meta(tc_article())
    assert plain["author"] == "无叶生花" and plain["is_profession_verified"] is True
    assert adapter.author_is_official(plain) is False  # 个人职业认证不算官方

    tencent = extract_author_meta(tc_article(official={"isTencent": True}))
    assert tencent["is_tencent"] is True and tencent["author_type"] == "I,O"
    assert adapter.author_is_official(tencent) is True

    internal = extract_author_meta(tc_article(official={"authorType": {"isInternalAuthor": 1}}))
    assert adapter.author_is_official(internal) is True

    missing = extract_author_meta("<html></html>")
    assert missing["author"] is None and adapter.author_is_official(missing) is False
    assert adapter.author_is_official({}) is False
    assert adapter.extract_author_meta(tc_article().encode("utf-8"))["author_uid"] == 2356176


async def test_adapters_only_return_whitelisted_urls() -> None:
    from app.crawl.whitelist import is_whitelisted

    def handler(request: httpx.Request) -> httpx.Response:
        return html_response(TC_HOME if request.url.host == "cloud.tencent.com" else MEITUAN_HOME)

    crawler, client = make_crawler(handler)
    async with client:
        for adapter in (TencentAdapter(crawler), MeituanAdapter(crawler)):
            got = await adapter.discover("ai", [], 50)
            assert got and all(is_whitelisted(c.url) for c in got)
