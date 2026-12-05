"""属性测试：URL 规范化幂等（Property 23）。

**Validates: Requirements 22.2, 22.14**

- 任意字符串（含任意 Unicode、控制字符、超长、非 http 协议）``normalize_url`` 都不抛异常；
- 合法结果再次规范化得到逐字符相同的 URL（幂等）；
- 非法输入返回 ``valid=False`` 且 ``reason`` 为 "URL 不合法"。
"""

from __future__ import annotations

from hypothesis import example, given
from hypothesis import strategies as st

from app.content.url_norm import (
    DEFAULT_TRACKING_PARAMS,
    INVALID_URL_REASON,
    MAX_URL_LENGTH,
    NormalizedUrl,
    normalize_url,
)

# ---------------------------------------------------------------------------
# 生成器
# ---------------------------------------------------------------------------

# 含代理码位（surrogate）、控制字符在内的任意 Unicode
_any_char = st.characters(blacklist_categories=())
arbitrary_text = st.text(alphabet=_any_char, max_size=300)

_ascii_word = st.text(alphabet="abcXYZ019-_.~%", min_size=0, max_size=8)
_nonempty_word = st.text(alphabet="abcXYZ019-_.~%", min_size=1, max_size=8)
_unicode_word = st.text(
    alphabet=st.characters(blacklist_categories=("Cc", "Cs", "Zs", "Zl", "Zp"), blacklist_characters="#?&=/@:[]\\"),
    min_size=1,
    max_size=6,
)
_word = st.one_of(_nonempty_word, _unicode_word)

schemes = st.sampled_from(["http", "https", "HTTP", "HTTPS", "Http", "hTTps"])

hosts = st.one_of(
    st.builds(lambda a, b: f"{a}.{b}", _nonempty_word, st.sampled_from(["com", "COM", "Example.ORG", "cn"])),
    st.sampled_from(["localhost", "LOCALHOST", "127.0.0.1", "例え.jp", "İstanbul.tr", "ΑΣ.gr"]),
    st.sampled_from(["[::1]", "[2001:DB8::1]", "[FE80::ABCD]", "[::ffff:192.168.0.1]"]),
)

ports = st.one_of(
    st.just(""),
    st.sampled_from([":80", ":443", ":0080", ":000443", ":8080", ":08080", ":0", ":65535", ":"]),
    st.integers(min_value=0, max_value=65535).map(lambda n: f":{n}"),
    st.integers(min_value=0, max_value=65535).map(lambda n: f":{n:08d}"),
)

userinfos = st.one_of(
    st.just(""),
    st.sampled_from(["user@", "User:Pass@", "@", ":@", "a:b:c@", "u%40x:p@", "用户:密码@"]),
)

segments = st.one_of(st.just(""), _word)
paths = st.one_of(
    st.just(""),
    st.just("/"),
    st.lists(segments, max_size=5).map(lambda segs: "/" + "/".join(segs)),
    st.builds(lambda p, s: p + s, st.lists(_word, max_size=4).map(lambda s: "/" + "/".join(s)), st.sampled_from(["/", "//", "///"])),
    st.sampled_from(["//", "///a//b//", "/a/./b/../c/"]),
)

_names = st.one_of(
    _ascii_word,
    st.sampled_from(["utm_source", "UTM_Medium", "Utm_Campaign", "uTm_", "spm", "SPM", "Spm", "id", "a", "A", "b", "ID"]),
    _unicode_word,
)
_values = st.one_of(_ascii_word, _unicode_word, st.sampled_from(["a=b", "a?b", "/x/", "%E4%BD%A0"]))
params = st.one_of(
    st.just(""),  # 空参数
    _names,  # 无值参数
    st.builds(lambda n, v: f"{n}={v}", _names, _values),
    st.builds(lambda n: f"{n}=", _names),  # 空值
    st.just("="),
    st.builds(lambda v: f"={v}", _values),  # 空名
)
queries = st.lists(params, max_size=6).map("&".join)
# 重复参数名
dup_queries = st.builds(
    lambda n, vs, extra: "&".join([f"{n}={v}" for v in vs] + extra),
    _names,
    st.lists(_values, min_size=2, max_size=4),
    st.lists(params, max_size=3),
)
query_parts = st.one_of(st.just(""), queries.map(lambda q: "?" + q), dup_queries.map(lambda q: "?" + q))

fragments = st.one_of(st.just(""), arbitrary_text.map(lambda f: "#" + f.replace("\x00", "")))


@st.composite
def structured_urls(draw: st.DrawFn) -> str:
    """接近真实的 URL；片段可出现在查询之前或之后（之前时其后的 ``?...`` 属于片段）。"""
    base = (
        draw(schemes)
        + "://"
        + draw(userinfos)
        + draw(hosts)
        + draw(ports)
        + draw(paths)
    )
    query = draw(query_parts)
    fragment = draw(fragments)
    if fragment and draw(st.booleans()):
        return base + fragment + query  # 片段在查询之前
    return base + query + fragment  # 片段在查询之后


tracking_lists = st.one_of(
    st.none(),
    st.just(DEFAULT_TRACKING_PARAMS),
    st.lists(st.sampled_from(["spm", "SPM", "from", "From", "ref", "id", "a", ""]), max_size=4),
)

# 非 http 协议或畸形 URL
malformed_urls = st.one_of(
    st.builds(
        lambda scheme, rest: f"{scheme}://{rest}",
        st.sampled_from(["ftp", "file", "javascript", "mailto", "ws", "wss", "data", "HTTPX", "h ttp"]),
        st.text(alphabet=_any_char, max_size=40),
    ),
    st.text(alphabet=_any_char, max_size=60).map(lambda s: "http:" + s),
    st.text(alphabet=_any_char, max_size=60).map(lambda s: "//" + s),
    st.sampled_from(["", " ", "http://", "https://", "http:///a", "http://[::1", "http://a:b/", "http://a:99999/", "http://h:1:2/", "://x"]),
)

# 超长：> 2048 字符的 URL
long_urls = st.integers(min_value=MAX_URL_LENGTH - 20, max_value=MAX_URL_LENGTH + 500).map(
    lambda n: "http://example.com/" + "a" * max(0, n - len("http://example.com/"))
)


# ---------------------------------------------------------------------------
# 断言
# ---------------------------------------------------------------------------


def _assert_invalid(result: NormalizedUrl) -> None:
    assert result.valid is False
    assert result.url is None
    assert result.reason == INVALID_URL_REASON == "URL 不合法"


def _assert_contract(raw: object, tracking: object) -> NormalizedUrl:
    """单次规范化满足契约；合法结果再规范化逐字符相同。"""
    first = normalize_url(raw, tracking)  # type: ignore[arg-type]  # 不应抛异常
    assert isinstance(first, NormalizedUrl)
    if first.valid:
        assert isinstance(first.url, str)
        assert len(first.url) <= MAX_URL_LENGTH
        assert first.reason is None
        second = normalize_url(first.url, tracking)  # type: ignore[arg-type]
        assert second.valid is True, f"合法结果被二次规范化判为非法：{first.url!r} -> {second.detail}"
        assert second.url == first.url, f"不幂等：{first.url!r} -> {second.url!r}"
    else:
        _assert_invalid(first)
    return first


# Feature: knowledge-agent-app, Property 23: URL 规范化幂等
@given(raw=arbitrary_text, tracking=tracking_lists)
@example(raw="", tracking=None)
@example(raw="http://example.com\x00", tracking=None)
@example(raw="http://İ.com/", tracking=None)
@example(raw="http://ΑΣ/?a=1", tracking=None)
def test_p23_arbitrary_string_never_raises_and_idempotent(raw: str, tracking: object) -> None:
    _assert_contract(raw, tracking)


# Feature: knowledge-agent-app, Property 23: URL 规范化幂等
@given(raw=structured_urls(), tracking=tracking_lists)
@example(raw="HTTP://User:Pass@EXAMPLE.com:0080//a//?b&&a=1&utm_X=1&SPM=2&b=3#frag?x=1", tracking=None)
@example(raw="https://[2001:DB8::1]:000443///?z=1&z=0&a#x", tracking=None)
@example(raw="http://h?#f", tracking=None)
@example(raw="http://h//", tracking=None)
def test_p23_structured_url_idempotent(raw: str, tracking: object) -> None:
    result = _assert_contract(raw, tracking)
    # 结构化策略生成的 URL 均以合法协议开头；片段在查询前后都不应使结果带有 ``#``
    if result.valid:
        assert "#" not in result.url  # type: ignore[operator]


# Feature: knowledge-agent-app, Property 23: URL 规范化幂等
@given(raw=st.one_of(malformed_urls, long_urls), tracking=tracking_lists)
@example(raw="http://example.com/" + "a" * MAX_URL_LENGTH, tracking=None)
@example(raw="ftp://example.com/a", tracking=None)
def test_p23_malformed_or_non_http_or_overlong_is_invalid_or_idempotent(raw: str, tracking: object) -> None:
    result = _assert_contract(raw, tracking)
    if len(raw) > MAX_URL_LENGTH:
        _assert_invalid(result)
    lowered = raw.lower()
    if not (lowered.startswith("http://") or lowered.startswith("https://")):
        _assert_invalid(result)


# Feature: knowledge-agent-app, Property 23: URL 规范化幂等
@given(raw=st.one_of(st.integers(), st.none(), st.binary(max_size=20), st.lists(st.text(max_size=3), max_size=3)))
def test_p23_non_string_input_is_invalid_without_raising(raw: object) -> None:
    _assert_invalid(normalize_url(raw))  # type: ignore[arg-type]


# Feature: knowledge-agent-app, Property 23: URL 规范化幂等
@given(raw=structured_urls())
def test_p23_default_tracking_matches_explicit_default(raw: str) -> None:
    """默认参数与显式传入默认跟踪参数列表等价，且默认调用同样幂等。"""
    assert normalize_url(raw) == normalize_url(raw, DEFAULT_TRACKING_PARAMS)
    _assert_contract(raw, DEFAULT_TRACKING_PARAMS)
