"""URL 规范化单元测试（需求 22.1、22.2、22.14）。"""

from __future__ import annotations

import pytest

from app.content.url_norm import INVALID_URL_REASON, normalize_url


def _ok(url: str, tracking: list[str] | None = None) -> str:
    result = normalize_url(url) if tracking is None else normalize_url(url, tracking)
    assert result.valid, result
    assert result.url is not None
    return result.url


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # (a) 片段，含片段在查询前后的情形
        ("http://a.com/p#frag", "http://a.com/p"),
        ("http://a.com/p?x=1#frag?y=2", "http://a.com/p?x=1"),
        ("http://a.com/p#frag?y=2", "http://a.com/p"),
        # (b) utm_ 与 spm，不区分大小写
        ("http://a.com/p?utm_source=x&a=1&UTM_Medium=y&SPM=z", "http://a.com/p?a=1"),
        # (c) 协议与主机名小写，路径大小写保持
        ("HTTP://Example.COM/Path", "http://example.com/Path"),
        # (d) 默认端口
        ("http://a.com:80/p", "http://a.com/p"),
        ("https://a.com:443/p", "https://a.com/p"),
        ("https://a.com:80/p", "https://a.com:80/p"),
        ("http://a.com:443/p", "http://a.com:443/p"),
        ("http://a.com:/p", "http://a.com/p"),
        # (e) 末尾斜杠
        ("http://a.com/p///", "http://a.com/p"),
        ("http://a.com/", "http://a.com/"),
        ("http://a.com", "http://a.com"),
        ("http://a.com//", "http://a.com"),
        # (f) 排序稳定
        ("http://a.com/?b=2&a=2&a=1&c", "http://a.com/?a=2&a=1&b=2&c"),
        # (g) 无参数不保留 ?
        ("http://a.com/p?utm_source=x", "http://a.com/p"),
        ("http://a.com/p?", "http://a.com/p"),
        ("http://a.com/p?&&", "http://a.com/p"),
        # 查询值含 ? = & 之外的特殊字符，保持原样
        ("http://a.com/p?q=a?b=c&a=%E4%B8%AD", "http://a.com/p?a=%E4%B8%AD&q=a?b=c"),
        # 用户信息、IPv6
        ("http://User:Pass@Host.com:80/p/", "http://User:Pass@host.com/p"),
        ("http://[::1]:80/p/", "http://[::1]/p"),
        ("http://[2001:DB8::1]:8080/", "http://[2001:db8::1]:8080/"),
    ],
)
def test_normalize_examples(raw: str, expected: str) -> None:
    assert _ok(raw) == expected


def test_custom_tracking_params_case_insensitive() -> None:
    assert _ok("http://a.com/?Foo=1&a=2&spm=3", ["FOO"]) == "http://a.com/?a=2&spm=3"


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "not a url",
        "ftp://a.com/",
        "mailto:a@b.com",
        "http:/a.com",
        "//a.com/p",
        "/relative/path",
        "http:///p",
        "http://[::1/p",
        "http://a.com:99999/",
        "http://a.com:abc/",
        "http://a b.com/",
        "http://a.com/\n",
        "http://" + "a" * 2048,
    ],
)
def test_invalid_urls_return_invalid_result(raw: str) -> None:
    result = normalize_url(raw)
    assert not result.valid
    assert result.url is None
    assert result.reason == INVALID_URL_REASON


def test_non_string_input_does_not_raise() -> None:
    assert not normalize_url(None).valid  # type: ignore[arg-type]
    assert not normalize_url(b"http://a.com/").valid  # type: ignore[arg-type]


def test_length_limit_boundary() -> None:
    prefix = "http://a.com/"
    assert normalize_url(prefix + "p" * (2048 - len(prefix))).valid
    assert not normalize_url(prefix + "p" * (2049 - len(prefix))).valid


@pytest.mark.parametrize(
    "raw",
    [
        "http://a.com",
        "http://a.com//",
        "http://a.com//x//",
        "http://a.com?a",
        "http://a.com/?a&&b=1&=v&=&b=0",
        "http://a.com/?x=a?b=c&y=d=e#f",
        "http://[::1]:80//",
        "http://u:p@A.COM:80/p/?z=1&utm_x=2&a=%41#h",
        "http://u@@h.com/",
        "http://@h.com/",
        "https://İ.COM/",
        "http://a.com/?中=1&a=2&ä=3",
    ],
)
def test_idempotent_on_edge_cases(raw: str) -> None:
    first = _ok(raw)
    assert _ok(first) == first
