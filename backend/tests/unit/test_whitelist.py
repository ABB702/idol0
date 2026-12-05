"""每日白名单匹配单元测试（需求 14.1、14.2）。"""

from __future__ import annotations

import pytest

from app.crawl.whitelist import (
    COMMUNITY,
    TECH_TEAM,
    TOUTIAO_ACCOUNT_TOKEN,
    WHITELIST,
    is_whitelisted,
    match_whitelist,
)


@pytest.mark.parametrize(
    "url",
    [
        "https://juejin.cn/post/123",
        "http://juejin.cn",
        "https://www.juejin.cn/post/1",
        "https://JUEJIN.CN/post/1#top",
        "https://cloud.tencent.com/developer",
        "https://cloud.tencent.com/developer/article/1",
        "https://www.cloud.tencent.com/developer/article/1?spm=x",
        "https://tech.meituan.com/2024/01/01/a.html",
        "https://tech.meituan.com/",
    ],
)
def test_whitelisted(url: str) -> None:
    assert is_whitelisted(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://evil-juejin.cn/post/1",
        "https://juejin.cn.evil.com/post/1",
        "https://juejin.cn@evil.com/post/1",
        "https://notjuejin.cn/",
        "https://cloud.tencent.com/",
        "https://cloud.tencent.com/product/cvm",
        "https://cloud.tencent.com/developers",
        "https://cloud.tencent.com/developer/../product",
        "https://zhuanlan.zhihu.com/p/1",
        "https://www.zhihu.com/question/1",
        "https://blog.csdn.net/a/article/details/1",
        "ftp://juejin.cn/a",
        "javascript:alert(1)",
        "juejin.cn/post/1",
        "",
        "https://",
        "https://juejin.cn:abc/",
    ],
)
def test_not_whitelisted(url: str) -> None:
    assert not is_whitelisted(url)


@pytest.mark.parametrize("bad", [None, 123, b"https://juejin.cn"])
def test_non_string_input_does_not_raise(bad) -> None:
    assert is_whitelisted(bad) is False


def test_overlong_url_rejected() -> None:
    assert not is_whitelisted("https://juejin.cn/" + "a" * 2100)


def test_zhihu_csdn_not_in_whitelist() -> None:
    domains = {e.domain for e in WHITELIST}
    assert not any("zhihu" in d or "csdn" in d for d in domains)


def test_match_details() -> None:
    m = match_whitelist("https://www.juejin.cn/post/1/")
    assert m is not None
    assert (m.site_key, m.category, m.host) == ("juejin.cn", COMMUNITY, "www.juejin.cn")
    assert m.url == "https://www.juejin.cn/post/1"

    m = match_whitelist("https://cloud.tencent.com/developer/x")
    assert m is not None and (m.site_key, m.category) == ("cloud.tencent.com/developer", COMMUNITY)

    m = match_whitelist("https://tech.meituan.com/a")
    assert m is not None and (m.site_key, m.category) == ("tech.meituan.com", TECH_TEAM)

    assert match_whitelist("https://example.com/") is None


def test_toutiao_requires_whitelisted_account_token() -> None:
    article = "https://web.toutiao.com/article/123"
    assert not is_whitelisted(article)
    assert not is_whitelisted(article, account_token="other-token")
    assert is_whitelisted(article, account_token=TOUTIAO_ACCOUNT_TOKEN)
    m = match_whitelist(article, account_token=TOUTIAO_ACCOUNT_TOKEN)
    assert m is not None and (m.site_key, m.category) == ("web.toutiao.com", TECH_TEAM)


def test_toutiao_user_page_token_in_url() -> None:
    ok = f"https://web.toutiao.com/c/user/token/{TOUTIAO_ACCOUNT_TOKEN}/?wid=1&tab=all"
    bad = "https://web.toutiao.com/c/user/token/OTHER/?wid=1&tab=all"
    assert is_whitelisted(ok)
    assert not is_whitelisted(bad)
    assert not is_whitelisted(ok, account_token="other-token")
    assert not is_whitelisted(bad, account_token=TOUTIAO_ACCOUNT_TOKEN)
