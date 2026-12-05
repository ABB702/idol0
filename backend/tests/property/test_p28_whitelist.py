"""属性测试：每日白名单匹配（Property 28，需求 14.1、14.2）。

采用"构造法"：先生成 URL 的各组成部分（协议、主机、路径段、查询、片段），再渲染成 URL 字符串；
期望值由组成部分经独立编写的预言函数 ``expected`` 得出，不调用被测的 ``match_whitelist`` /
``normalize_url``，也不复用被测模块里的白名单常量。

**Validates: Requirements 14.1, 14.2**
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from app.crawl.whitelist import is_whitelisted

# ---------------------------------------------------------------- 独立的预言常量

TOKEN = "MS4wLjABAAAAVKlHQZBJGZmdsWK7YD2J35tCaIoSsZnMTKNkAzw6qEE"  # requirements.md Glossary「每日白名单」
JUEJIN = "juejin.cn"
TENCENT = "cloud.tencent.com"
MEITUAN = "tech.meituan.com"
TOUTIAO = "web.toutiao.com"
ALL_DOMAINS = [JUEJIN, TENCENT, MEITUAN, TOUTIAO]
FREE_DOMAINS = [JUEJIN, MEITUAN]  # 不限路径、无 token 要求
REMOVED_DOMAINS = ["zhihu.com", "csdn.net"]  # 已按确认方案移除，不得命中


def _resolve(segs: list[str]) -> list[str]:
    """独立的 ``.`` / ``..`` 路径段消解（栈实现）。"""
    stack: list[str] = []
    for seg in segs:
        if seg == ".":
            continue
        if seg == "..":
            if stack:
                stack.pop()
            continue
        stack.append(seg)
    return stack


def expected(host: str, segs: list[str], account_token: str | None) -> bool:
    """预言：主机（已小写）、路径段、归属账号 token → 是否在白名单。"""
    resolved = _resolve(segs)
    for dom in ALL_DOMAINS:
        if host != dom and not host.endswith("." + dom):
            continue
        if dom == TENCENT:
            return len(resolved) >= 1 and resolved[0] == "developer"
        if dom == TOUTIAO:
            tokens: list[str] = []
            if len(resolved) >= 4 and resolved[:3] == ["c", "user", "token"]:
                tokens.append(resolved[3])
            if account_token is not None:
                tokens.append(account_token)
            return bool(tokens) and all(t == TOKEN for t in tokens)
        return True
    return False


# ---------------------------------------------------------------- 策略

_label_st = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=8)
subdomain_st = st.lists(_label_st, min_size=0, max_size=3).map(lambda ls: "".join(l + "." for l in ls))

_seg_st = st.one_of(
    st.sampled_from([".", "..", "developer", "developers", "Developer", "c", "user", "token", TOKEN, "x"]),
    st.text(alphabet="abcXYZ019-_~", min_size=1, max_size=6),
)
generic_segs_st = st.lists(_seg_st, min_size=0, max_size=5)
_token_seg_st = st.one_of(st.just(TOKEN), st.text(alphabet="abcXYZ019-_", min_size=1, max_size=12))
user_page_segs_st = st.builds(
    lambda tok, rest: ["c", "user", "token", tok, *rest], _token_seg_st, st.lists(_seg_st, max_size=2)
)
segs_st = st.one_of(generic_segs_st, user_page_segs_st)

developer_segs_st = st.builds(
    lambda rest: ["developer", *rest],
    st.lists(st.one_of(st.just("x"), st.text(alphabet="abc019-_", min_size=1, max_size=5)), max_size=3),
)

query_st = st.lists(st.sampled_from(["a=1", "b=2", "utm_source=x", "spm=1.2", "q=juejin.cn"]), max_size=3)
fragment_st = st.text(alphabet=st.characters(blacklist_categories=("Cc", "Cs")), max_size=10)
scheme_st = st.sampled_from(["http", "https"])
token_param_st = st.one_of(st.none(), st.just(TOKEN), st.sampled_from(["", "wrong", TOKEN.lower(), TOKEN + "x"]))


@st.composite
def mixed_case(draw: st.DrawFn, text: str) -> str:
    """把 text 的每个字母随机转成大写或小写。"""
    flags = draw(st.lists(st.booleans(), min_size=len(text), max_size=len(text)))
    return "".join(c.upper() if f else c.lower() for c, f in zip(text, flags, strict=True))


def render(
    scheme: str,
    host: str,
    segs: list[str],
    *,
    trailing: int = 0,
    query: list[str] | None = None,
    fragment: str | None = None,
    port: bool = False,
) -> str:
    path = "/" + "/".join(segs) if segs else ""
    path += "/" * trailing
    url = f"{scheme}://{host}"
    if port:
        url += ":80" if scheme.lower() == "http" else ":443"
    url += path
    if query:
        url += "?" + "&".join(query)
    if fragment is not None:
        url += "#" + fragment
    return url


# ---------------------------------------------------------------- 属性


# Feature: knowledge-agent-app, Property 28: 每日白名单匹配
@settings(max_examples=300, deadline=None)
@given(
    data=st.data(),
    domain=st.sampled_from(ALL_DOMAINS + REMOVED_DOMAINS),
    sub=subdomain_st,
    scheme=scheme_st,
    segs=segs_st,
    trailing=st.integers(0, 3),
    query=query_st,
    fragment=st.one_of(st.none(), fragment_st),
    port=st.booleans(),
    token=token_param_st,
)
def test_match_agrees_with_oracle(data, domain, sub, scheme, segs, trailing, query, fragment, port, token):
    """任意协议/大小写/子域名/路径/查询/片段/默认端口：结果与预言一致。"""
    host_lower = sub + domain
    host = data.draw(mixed_case(host_lower))
    scheme_cased = data.draw(mixed_case(scheme))
    url = render(scheme_cased, host, segs, trailing=trailing, query=query, fragment=fragment, port=port)
    assert is_whitelisted(url, token) is expected(host_lower, segs, token)


# Feature: knowledge-agent-app, Property 28: 每日白名单匹配
@settings(max_examples=200, deadline=None)
@given(
    data=st.data(),
    sub=subdomain_st,
    scheme=scheme_st,
    free_segs=generic_segs_st,
    dev_segs=developer_segs_st,
    trailing=st.integers(0, 2),
    query=query_st,
    fragment=st.one_of(st.none(), fragment_st),
    port=st.booleans(),
)
def test_whitelisted_domain_and_subdomains_match(data, sub, scheme, free_segs, dev_segs, trailing, query, fragment, port):
    """白名单域名及其任意子域名命中：不限路径站点任意路径；腾讯云开发者社区仅 /developer 下。"""
    for domain in FREE_DOMAINS:
        host = data.draw(mixed_case(sub + domain))
        assert is_whitelisted(render(scheme, host, free_segs, trailing=trailing, query=query, fragment=fragment, port=port))
    host = data.draw(mixed_case(sub + TENCENT))
    assert is_whitelisted(render(scheme, host, dev_segs, trailing=trailing, query=query, fragment=fragment, port=port))
    # 头条：正确 token 通过参数传入时，任意路径（不含冲突的用户页）命中
    host = data.draw(mixed_case(sub + TOUTIAO))
    assert is_whitelisted(render(scheme, host, ["article", *free_segs[:1]], query=query, fragment=fragment), TOKEN)


# Feature: knowledge-agent-app, Property 28: 每日白名单匹配
@settings(max_examples=200, deadline=None)
@given(
    sub=subdomain_st,
    scheme=scheme_st,
    tail=st.lists(st.text(alphabet="abc019-_", min_size=1, max_size=5), max_size=3),
    query=query_st,
)
def test_tencent_requires_developer_path_prefix(sub, scheme, tail, query):
    """cloud.tencent.com 仅 /developer 及其子路径命中；按路径段边界匹配并先消解 ``..``。"""
    host = sub + TENCENT
    assert is_whitelisted(render(scheme, host, ["developer", *tail], query=query))
    assert is_whitelisted(render(scheme, host, ["developer"], trailing=2, query=query))
    assert is_whitelisted(render(scheme, host, ["developer", ".", *tail], query=query))
    assert is_whitelisted(render(scheme, host, ["x", "..", "developer", *tail], query=query))
    # 不命中：根路径、段边界、越界、大小写不同、其它路径
    assert not is_whitelisted(render(scheme, host, [], query=query))
    assert not is_whitelisted(render(scheme, host, [], trailing=1, query=query))
    assert not is_whitelisted(render(scheme, host, ["developers", *tail], query=query))
    assert not is_whitelisted(render(scheme, host, ["developer-x", *tail], query=query))
    assert not is_whitelisted(render(scheme, host, ["developer", "..", "x", *tail], query=query))
    assert not is_whitelisted(render(scheme, host, ["developer", ".."], query=query))
    assert not is_whitelisted(render(scheme, host, ["Developer", *tail], query=query))
    assert not is_whitelisted(render(scheme, host, ["x", "developer", *tail], query=query))


# Feature: knowledge-agent-app, Property 28: 每日白名单匹配
@settings(max_examples=300, deadline=None)
@given(
    data=st.data(),
    domain=st.sampled_from(ALL_DOMAINS),
    scheme=scheme_st,
    segs=st.one_of(developer_segs_st, generic_segs_st),
    token=token_param_st,
    form=st.sampled_from(["hyphen", "glued", "suffix", "userinfo", "userinfo_pw", "path", "query", "fragment"]),
)
def test_lookalike_hosts_never_match(data, domain, scheme, segs, token, form):
    """``evil-<域名>``、``<域名>.evil.com``、``<域名>@evil.com``、域名出现在路径/查询/片段里：均不命中。"""
    # 头条再给出正确 token，也不应使仿冒主机命中
    token = TOKEN if domain == TOUTIAO else token
    rest = "/".join(["developer", *segs]) if domain == TENCENT else "/".join(segs)
    tail = "/" + rest if rest else ""
    d = data.draw(mixed_case(domain))
    if form == "hyphen":
        url = f"{scheme}://evil-{d}{tail}"
    elif form == "glued":
        url = f"{scheme}://evil{d}{tail}"
    elif form == "suffix":
        url = f"{scheme}://{d}.evil.com{tail}"
    elif form == "userinfo":
        url = f"{scheme}://{d}@evil.com{tail}"
    elif form == "userinfo_pw":
        url = f"{scheme}://{d}:80@evil.com{tail}"
    elif form == "path":
        url = f"{scheme}://evil.com/{d}{tail}"
    elif form == "query":
        url = f"{scheme}://evil.com/x?u={scheme}://{d}{tail}"
    else:
        url = f"{scheme}://evil.com/x#{scheme}://{d}{tail}"
    assert is_whitelisted(url, token) is False


# Feature: knowledge-agent-app, Property 28: 每日白名单匹配
@settings(max_examples=200, deadline=None)
@given(
    domain=st.sampled_from(ALL_DOMAINS),
    proto=st.sampled_from(["ftp", "file", "ws", "wss", "gopher", "ssh", "javascript", "data", "FTP"]),
    segs=generic_segs_st,
    n_extra=st.integers(1, 200),
)
def test_non_http_and_unparsable_urls_are_false(domain, proto, segs, n_extra):
    """非 http/https 协议、无法解析、超长 URL：返回 False 且不抛异常。"""
    path = "/" + "/".join(["developer", *segs])
    bad = [
        f"{proto}://{domain}{path}",
        f"{domain}{path}",  # 无协议
        f"//{domain}{path}",
        f"{proto}:{domain}{path}",
        "",
        "http://",
        "https:///x",
        f"http://{domain}:99999{path}",
        f"http://{domain}:abc{path}",
        f"http://[{domain}{path}",
        f"http://{domain} x{path}",
        f"http://{domain}\\@evil.com{path}",
        f"https://{domain}{path}\x00",
        f"https://{domain}{path}\n",
        # 超长：总长度必然 > 2048
        f"https://{domain}{path}/" + "a" * (2048 + n_extra),
    ]
    for url in bad:
        assert is_whitelisted(url, TOKEN) is False


# Feature: knowledge-agent-app, Property 28: 每日白名单匹配
@settings(max_examples=200, deadline=None)
@given(
    value=st.one_of(
        st.none(),
        st.booleans(),
        st.integers(),
        st.floats(),
        st.binary(max_size=40),
        st.just(b"https://juejin.cn/post/1"),
        st.lists(st.text(max_size=10), max_size=3),
        st.dictionaries(st.text(max_size=3), st.integers(), max_size=2),
        st.tuples(st.just("https://juejin.cn/post/1")),
    ),
    text=st.text(max_size=60),
)
def test_non_string_and_garbage_inputs_never_raise(value, text):
    """非字符串输入返回 False；任意文本不抛异常；不含 ``://`` 的文本一律不命中。"""
    assert is_whitelisted(value) is False  # type: ignore[arg-type]
    assert is_whitelisted(value, TOKEN) is False  # type: ignore[arg-type]
    result = is_whitelisted(text, TOKEN)
    assert isinstance(result, bool)
    if "://" not in text:
        assert result is False


# Feature: knowledge-agent-app, Property 28: 每日白名单匹配
@settings(max_examples=300, deadline=None)
@given(
    data=st.data(),
    sub=subdomain_st,
    scheme=scheme_st,
    tail=st.lists(st.text(alphabet="abc019-_", min_size=1, max_size=5), max_size=2),
    # 空串不能作路径段（会退化为无 token 的 /c/user/token），空 account_token 由预言测试覆盖
    other=st.sampled_from(["wrong", TOKEN.lower(), TOKEN[:-1], TOKEN + "x", "MS4w"]),
    query=query_st,
)
def test_toutiao_requires_matching_account_token(data, sub, scheme, tail, other, query):
    """web.toutiao.com：无 token / 错误 token 不命中；正确 token（参数或用户页 URL）命中；两处冲突不命中。"""
    host = data.draw(mixed_case(sub + TOUTIAO))
    article = ["article", *tail]
    user_ok = ["c", "user", "token", TOKEN, *tail]
    user_bad = ["c", "user", "token", other, *tail]

    # 文章 URL：无 token / 错误 token → 不命中；正确 token → 命中
    assert not is_whitelisted(render(scheme, host, article, query=query))
    assert not is_whitelisted(render(scheme, host, article, query=query), None)
    assert not is_whitelisted(render(scheme, host, article, query=query), other)
    assert is_whitelisted(render(scheme, host, article, query=query), TOKEN)

    # 用户页 URL 自带 token
    assert is_whitelisted(render(scheme, host, user_ok, query=query))
    assert is_whitelisted(render(scheme, host, user_ok, trailing=1, query=query), TOKEN)
    assert not is_whitelisted(render(scheme, host, user_bad, query=query))
    # 两处冲突 → 不命中（无论哪一处是错的）
    assert not is_whitelisted(render(scheme, host, user_ok, query=query), other)
    assert not is_whitelisted(render(scheme, host, user_bad, query=query), TOKEN)


# Feature: knowledge-agent-app, Property 28: 每日白名单匹配
@settings(max_examples=200, deadline=None)
@given(
    data=st.data(),
    domain=st.sampled_from(REMOVED_DOMAINS),
    sub=subdomain_st,
    scheme=scheme_st,
    segs=segs_st,
    query=query_st,
    token=token_param_st,
)
def test_zhihu_and_csdn_never_match(data, domain, sub, scheme, segs, query, token):
    """知乎与 CSDN 域名及其子域名一律不命中（已从白名单移除）。"""
    host = data.draw(mixed_case(sub + domain))
    assert is_whitelisted(render(scheme, host, ["developer", *segs], query=query), token) is False
    assert is_whitelisted(render(scheme, host, segs, query=query), token) is False
    assert is_whitelisted(render(scheme, host, [], trailing=1), TOKEN) is False


# Feature: knowledge-agent-app, Property 28: 每日白名单匹配
@settings(max_examples=300, deadline=None)
@given(
    data=st.data(),
    domain=st.sampled_from(ALL_DOMAINS + REMOVED_DOMAINS + ["evil.com"]),
    sub=subdomain_st,
    scheme=scheme_st,
    segs=segs_st,
    token=token_param_st,
    extra_trailing=st.integers(1, 3),
    fragment=fragment_st,
    tracking=st.sampled_from(["utm_source=a", "utm_medium=b&utm_campaign=c", "spm=1.2.3", "UTM_TERM=z"]),
    port=st.booleans(),
)
def test_match_is_invariant_under_url_normalization(
    data, domain, sub, scheme, segs, token, extra_trailing, fragment, tracking, port
):
    """对 URL 加片段、utm / spm 参数、协议与主机大小写、默认端口、末尾斜杠，结果不变。"""
    host_lower = sub + domain
    base = render(scheme, host_lower, segs)
    want = is_whitelisted(base, token)
    assert want is expected(host_lower, segs, token)

    host = data.draw(mixed_case(host_lower))
    scheme_cased = data.draw(mixed_case(scheme))
    variants = [
        render(scheme, host_lower, segs, fragment=fragment),
        render(scheme, host_lower, segs, query=[tracking]),
        render(scheme_cased, host, segs),
        render(scheme, host_lower, segs, port=port),
        render(scheme, host_lower, segs, trailing=extra_trailing),
        render(scheme_cased, host, segs, trailing=extra_trailing, query=[tracking], fragment=fragment, port=port),
    ]
    for variant in variants:
        assert is_whitelisted(variant, token) is want
