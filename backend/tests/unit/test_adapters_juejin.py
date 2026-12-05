"""掘金适配器单元测试（httpx.MockTransport，无真实网络）。

夹具由真实接口 / 页面结构裁剪而来（结构结论见 ``app.crawl.adapters.juejin`` 的文档字符串）。
"""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from app.content.document import validate_document
from app.content.parser import parse_html
from app.crawl.adapters.base import FetchErrorKind, SourceAdapter
from app.crawl.adapters.juejin import (
    CATEGORY_AI,
    CATEGORY_BACKEND,
    CATEGORY_FRONTEND,
    JuejinAdapter,
    extract_author_meta,
    parse_feed,
)
from app.crawl.crawler import Crawler
from app.crawl.rate_limit import HostRateLimiter
from app.crawl.robots import RobotsCache

HTML = {"content-type": "text/html; charset=utf-8"}
JSON_HEADERS = {"content-type": "application/json; charset=utf-8"}


def make_crawler(
    handler: Callable[[httpx.Request], httpx.Response], robots_txt: dict[str, str] | None = None
) -> tuple[Crawler, httpx.AsyncClient]:
    now = [0.0]

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    def transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            text = (robots_txt or {}).get(request.url.host)
            return httpx.Response(200, text=text) if text is not None else httpx.Response(404, text="")
        return handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    crawler = Crawler(
        client,
        robots=RobotsCache(client, clock=lambda: now[0]),
        limiter=HostRateLimiter(clock=lambda: now[0], sleep=fake_sleep),
    )
    return crawler, client


def item(
    article_id: str,
    title: str,
    *,
    brief: str = "",
    tags: tuple[str, ...] = (),
    user: str = "作者甲",
    org: dict | None = None,
    ctime: str = "1786758843",
) -> dict:
    return {
        "article_id": article_id,
        "article_info": {
            "article_id": article_id,
            "title": title,
            "brief_content": brief,
            "ctime": ctime,
            "content": "",
        },
        "author_user_info": {
            "user_id": "465848661970824",
            "user_name": user,
            "company": "某公司",
            "job_title": "工程师",
            "identity": 0,
            "is_vip": False,
        },
        "tags": [{"tag_id": str(i), "tag_name": t} for i, t in enumerate(tags)],
        "org": org if org is not None else {"is_followed": False},
    }


def feed(items: list[dict], *, cursor: str = "20", has_more: bool = True) -> dict:
    return {"err_no": 0, "err_msg": "success", "data": items, "cursor": cursor, "has_more": has_more}


def json_response(payload: object, status: int = 200) -> httpx.Response:
    return httpx.Response(status, content=json.dumps(payload).encode("utf-8"), headers=JSON_HEADERS)


ARTICLE_HTML = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>为什么越来越多人用 Pi - 掘金</title>
<meta itemprop="datePublished" content="2026-08-15T01:54:03.000Z">
</head><body>
<div class="main-header"><nav>首页 沸点</nav></div>
<article class="article" itemscope itemtype="http://schema.org/Article">
<h1 class="article-title">为什么越来越多人用 Pi</h1>
<div class="author-info-block"><div class="author-info-box">
<div class="author-name"><a class="username" href="/user/1/posts"><span class="name">苏三说技术</span></a></div>
<div class="meta-box"><time datetime="2026-08-15T01:54:03.000Z">2026-08-15</time></div></div></div>
<div id="article-root" itemprop="articleBody" class="main">
<div class="article-viewer markdown-body result"><style>.markdown-body{line-height:1.75}</style>
<h2>前言</h2>
<p>最近这段时间，我的技术群几乎被同一个名字刷屏了，它就是 Pi。</p>
<pre><code class="language-bash">npm install -g pi-coding-agent</code></pre>
<p>深入研究之后，我发现它的系统提示词非常短，这是它与其他工具最大的不同。当别人都在往工具里堆叠功能的时候，它选择了极简路线，
只保留读文件、写文件、执行命令和编辑四个基础能力，其余的一切都交给用户通过扩展来完成，这样既降低了上下文开销，也让行为更可预测。</p>
</div></div></article>
<aside>相关推荐 广告</aside></body></html>"""


# ---------------------------------------------------------------- parse_feed


def test_parse_feed_extracts_fields_and_skips_bad_items() -> None:
    payload = feed(
        [
            item("7001", "  标题  一 ", brief="摘要\n内容", tags=("前端", "Vue")),
            item("7001", "重复条目"),
            item("abc", "非数字 ID"),
            item("7002", "   "),
            {"article_id": "7003"},
            "not-a-dict",
            item("7004", "第二篇", ctime="bad"),
        ]
    )
    items, cursor, has_more = parse_feed(payload)
    assert [i["url"] for i in items] == [
        "https://juejin.cn/post/7001",
        "https://juejin.cn/post/7004",
    ]
    first = items[0]
    assert first["title"] == "标题 一"
    assert first["summary"] == "摘要 内容"
    assert first["tags"] == ["前端", "Vue"]
    assert first["author"] == "作者甲"
    assert first["published_at"].startswith("2026-")
    assert items[1]["published_at"] is None
    assert (cursor, has_more) == ("20", True)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"err_no": 2, "err_msg": "参数错误", "data": None},
        {"err_no": 0, "data": None},
        {"data": []},
    ],
)
def test_parse_feed_rejects_bad_structure(payload: object) -> None:
    with pytest.raises(ValueError):
        parse_feed(payload)


# ---------------------------------------------------------------- 官方认证


def test_author_is_official_only_for_org_accounts() -> None:
    adapter = JuejinAdapter(make_crawler(lambda r: httpx.Response(500))[0])
    person = extract_author_meta(item("1", "t"))
    org = extract_author_meta(item("2", "t", org={"is_followed": False, "org_info": {"org_id": "9"}}))
    empty_org = extract_author_meta(item("3", "t", org={"is_followed": False, "org_info": {}}))
    assert person["is_org"] is False and person["author"] == "作者甲"
    assert adapter.author_is_official(person) is False
    assert adapter.author_is_official(org) is True
    assert adapter.author_is_official(empty_org) is False
    assert adapter.author_is_official({}) is False
    assert extract_author_meta({})["is_org"] is False  # 缺失字段不抛异常


# ---------------------------------------------------------------- discover


async def test_discover_filters_by_keywords_and_posts_expected_body() -> None:
    bodies: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST" and req.url.host == "api.juejin.cn"
        bodies.append(json.loads(req.content))
        return json_response(
            feed(
                [
                    item("101", "Vue3 响应式原理实践", brief="踩坑记录", tags=("前端",)),
                    item("102", "今天吃什么", brief="闲聊"),
                    item("103", "React 性能优化", tags=("React.js",), org={"org_info": {"org_id": "1"}}),
                ],
                has_more=False,
            )
        )

    crawler, client = make_crawler(handler)
    async with client:
        adapter = JuejinAdapter(crawler)
        assert isinstance(adapter, SourceAdapter)
        cands = await adapter.discover("前端", [], 10)
    assert [c.url for c in cands] == ["https://juejin.cn/post/101", "https://juejin.cn/post/103"]
    assert cands[0].site_key == "juejin.cn" and cands[0].author == "作者甲"
    assert cands[0].extra["topic"] == "前端" and cands[0].extra["tags"] == ["前端"]
    assert adapter.author_is_official(cands[0].extra["author_meta"]) is False
    assert adapter.author_is_official(cands[1].extra["author_meta"]) is True
    assert bodies == [
        {"id_type": 2, "sort_type": 200, "cate_id": CATEGORY_FRONTEND, "cursor": "0", "limit": 20}
    ]
    assert adapter.last_errors == []


async def test_discover_pages_with_cursor_and_respects_limit() -> None:
    cursors: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        cursors.append(body["cursor"])
        if body["cursor"] == "0":
            return json_response(feed([item("201", "Spring Boot 实战")], cursor="20"))
        return json_response(feed([item("202", "Spring 事务踩坑"), item("203", "Spring 缓存")], cursor="40"))

    crawler, client = make_crawler(handler)
    async with client:
        cands = await JuejinAdapter(crawler).discover("java后端", ["Spring"], 2)
        assert [c.url for c in cands] == ["https://juejin.cn/post/201", "https://juejin.cn/post/202"]
        assert cursors == ["0", "20"]
        assert await JuejinAdapter(crawler).discover("java后端", ["Spring"], 0) == []


async def test_discover_topic_category_mapping_and_unknown_topic() -> None:
    cates: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        cates.append(json.loads(req.content)["cate_id"])
        return json_response(feed([], has_more=False))

    crawler, client = make_crawler(handler)
    async with client:
        adapter = JuejinAdapter(crawler)
        await adapter.discover("ai", [], 5)
        await adapter.discover("音视频", [], 5)
        assert await adapter.discover("不存在的主题", [], 5) == []
    assert cates == [CATEGORY_AI, CATEGORY_FRONTEND, CATEGORY_BACKEND]


async def test_discover_stops_at_max_pages_and_repeated_cursor() -> None:
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        calls.append(body["cursor"])
        return json_response(feed([item(str(300 + len(calls)), "无关内容")], cursor=str(len(calls))))

    crawler, client = make_crawler(handler)
    async with client:
        await JuejinAdapter(crawler, max_pages=3).discover("ai", ["LLM"], 5)
    assert calls == ["0", "1", "2"]


@pytest.mark.parametrize(
    ("response", "kind"),
    [
        (httpx.Response(500, text="boom"), FetchErrorKind.HTTP_STATUS),
        (httpx.Response(200, content=b"<html>not json</html>", headers=JSON_HEADERS), FetchErrorKind.UNSUPPORTED_CONTENT_TYPE),
        (json_response({"err_no": 2, "err_msg": "参数错误", "data": None}), FetchErrorKind.UNSUPPORTED_CONTENT_TYPE),
    ],
)
async def test_discover_api_failure_is_recorded_not_raised(response: httpx.Response, kind: FetchErrorKind) -> None:
    crawler, client = make_crawler(lambda req: response)
    async with client:
        adapter = JuejinAdapter(crawler)
        assert await adapter.discover("ai", [], 5) == []
    assert [e.kind for e in adapter.last_errors] == [kind]


async def test_discover_robots_denied_for_api_is_recorded() -> None:
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url))
        return json_response(feed([]))

    crawler, client = make_crawler(handler, robots_txt={"api.juejin.cn": "User-agent: *\nDisallow: /"})
    async with client:
        adapter = JuejinAdapter(crawler)
        assert await adapter.discover("ai", [], 5) == []
    assert calls == []
    assert [e.kind for e in adapter.last_errors] == [FetchErrorKind.ROBOTS_DENIED]


async def test_discover_failure_in_one_category_does_not_block_next() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if json.loads(req.content)["cate_id"] == CATEGORY_FRONTEND:
            return httpx.Response(503)
        return json_response(feed([item("401", "WebRTC 实践")], has_more=False))

    crawler, client = make_crawler(handler)
    async with client:
        adapter = JuejinAdapter(crawler)
        cands = await adapter.discover("音视频", [], 5)
    assert [c.url for c in cands] == ["https://juejin.cn/post/401"]
    assert len(adapter.last_errors) == 1


# ---------------------------------------------------------------- fetch + 解析


async def test_fetch_and_parse_article_page() -> None:
    crawler, client = make_crawler(lambda req: httpx.Response(200, content=ARTICLE_HTML.encode("utf-8"), headers=HTML))
    async with client:
        adapter = JuejinAdapter(crawler)
        page = await adapter.fetch("https://juejin.cn/post/7673855455463800847")
    doc = parse_html(
        page.content,
        page.headers,
        page.final_url,
        main_node_selectors=adapter.main_node_selectors(),
        author_selectors=adapter.author_selectors(),
    )
    assert validate_document(doc) == []
    text = json.dumps([repr(b) for b in doc.blocks], ensure_ascii=False)
    assert "系统提示词非常短" in text
    assert "line-height" not in text and "相关推荐" not in text and "首页 沸点" not in text
    assert "npm install -g pi-coding-agent" in text
    assert doc.meta.author == "苏三说技术"
    assert doc.meta.published_at is not None and doc.meta.published_at.startswith("2026-08-15")
    assert doc.meta.source_site == "juejin.cn"


async def test_fetch_http_error_raises() -> None:
    from app.crawl.adapters.base import FetchError

    crawler, client = make_crawler(lambda req: httpx.Response(404, text="nf", headers=HTML))
    async with client:
        with pytest.raises(FetchError) as ei:
            await JuejinAdapter(crawler).fetch("https://juejin.cn/post/1")
    assert ei.value.kind is FetchErrorKind.HTTP_STATUS
