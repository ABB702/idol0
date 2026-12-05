"""Property 29：首次构建链接过滤（需求 12.2）。

预言函数 ``_oracle`` 不复用被测代码的任何解析逻辑：URL 由各组成部分（协议、主机、端口、
路径段、查询串、片段）拼装而成，期望值直接由这些组成部分计算。

**Validates: Requirements 12.2**
"""

from __future__ import annotations

import dataclasses
import re

from hypothesis import given, settings
from hypothesis import strategies as st

from app.crawl.link_filter import DEFAULT_SITE_CONFIGS, SiteLinkConfig, accept_link

_DEFAULT_PORT = {"http": 80, "https": 443}
_SEG_ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
_KW_ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_/"

_segment = st.text(_SEG_ALPHABET, min_size=1, max_size=6)
_keyword = st.text(_KW_ALPHABET, min_size=1, max_size=8)
_keywords = st.lists(_keyword, min_size=0, max_size=20)


def _mixed_case(s: str) -> st.SearchStrategy[str]:
    return st.lists(st.booleans(), min_size=len(s), max_size=len(s)).map(
        lambda flags: "".join(c.upper() if f else c.lower() for c, f in zip(s, flags, strict=True))
    )


# --------------------------------------------------------------------------- 预言函数

_ENTRY_RE = re.compile(r"^(https?)://([^/:?#]+)(?::(\d+))?", re.IGNORECASE)


def _effective_port(scheme: str, port: str | None) -> int | None:
    if not port:
        return None
    p = int(port)
    return None if p == _DEFAULT_PORT[scheme] else p


def _resolve(segs: list[str]) -> list[str]:
    stack: list[str] = []
    for s in segs:
        if s == ".":
            continue
        if s == "..":
            if stack:
                stack.pop()
            continue
        stack.append(s)
    return stack


def _oracle(spec: dict, cfg: SiteLinkConfig, is_entry: bool) -> bool:
    m = _ENTRY_RE.match(cfg.entry_url)
    assert m is not None
    e_scheme = m.group(1).lower()
    e_origin = (e_scheme, m.group(2).lower(), _effective_port(e_scheme, m.group(3)))
    scheme = spec["scheme"].lower()
    origin = (scheme, spec["host"].lower(), _effective_port(scheme, spec["port"]))
    if origin != e_origin:
        return False
    path = "/" + "/".join(_resolve(spec["segs"]))
    if not (path.rstrip("/") + "/").startswith(cfg.path_prefix):
        return False
    kws = [k.lower() for k in cfg.path_keywords]
    return not kws or any(k in path.lower() for k in kws) or is_entry


def _build_url(spec: dict, extras: bool = True) -> str:
    segs = spec["segs"]
    if segs:
        path = "/" + "/".join(segs) + ("/" if spec["trailing_slash"] else "")
    else:
        path = "/" if (spec["slash_when_empty"] or spec["query"]) else ""
    port = f":{spec['port']}" if spec["port"] is not None else ""
    url = f"{spec['scheme']}://{spec['host']}{port}{path}"
    if extras:
        if spec["query"]:
            url += "?" + spec["query"]
        if spec["fragment"] is not None:
            url += "#" + spec["fragment"]
    return url


# --------------------------------------------------------------------------- 策略

_custom_entry = st.builds(
    lambda scheme, host, port: f"{scheme}://{host}{':' + port if port else ''}/start",
    st.sampled_from(["http", "https"]),
    st.sampled_from(["example.com", "docs.example.org", "localhost"]),
    st.sampled_from([None, "80", "443", "8080", "3000"]),
)
_custom_prefix = st.lists(_segment, min_size=0, max_size=3).map(
    lambda segs: "/" + "".join(s + "/" for s in segs)
)


@st.composite
def _configs(draw: st.DrawFn) -> SiteLinkConfig:
    kind = draw(st.sampled_from(["default", "default_override", "custom"]))
    if kind == "default":
        return draw(st.sampled_from(list(DEFAULT_SITE_CONFIGS.values())))
    if kind == "default_override":
        base = draw(st.sampled_from(list(DEFAULT_SITE_CONFIGS.values())))
        return dataclasses.replace(
            base, path_prefix=draw(_custom_prefix), path_keywords=tuple(draw(_keywords))
        )
    return SiteLinkConfig(draw(_custom_entry), draw(_custom_prefix), tuple(draw(_keywords)), 3, 100)


@st.composite
def _url_spec(draw: st.DrawFn, cfg: SiteLinkConfig) -> dict:
    m = _ENTRY_RE.match(cfg.entry_url)
    assert m is not None
    e_scheme, e_host, e_port = m.group(1).lower(), m.group(2), m.group(3)

    # 协议：同/异，大小写混合
    scheme = draw(st.sampled_from(["http", "https"]) | st.just(e_scheme))
    scheme = draw(_mixed_case(scheme))

    # 主机：同域（大小写变化）/ 子域 / 后缀攻击 / 前缀攻击 / 完全不同
    host_kind = draw(st.sampled_from(["same", "same", "same", "sub", "suffix", "prefix", "other"]))
    host = {
        "same": e_host,
        "sub": "www." + e_host,
        "suffix": e_host + ".evil.test",
        "prefix": "evil-" + e_host,
        "other": draw(st.sampled_from(list(DEFAULT_SITE_CONFIGS) + ["unrelated.test"])),
    }[host_kind]
    host = draw(_mixed_case(host))

    # 端口：无 / 空 / 默认 / 入口端口 / 其他
    port = draw(st.sampled_from([None, None, "", "80", "443", e_port, "8080", "3000"]))

    # 路径段：前缀内外、近似前缀、大小写变化、随机
    prefix_segs = [s for s in cfg.path_prefix.split("/") if s]
    extra = draw(st.lists(_segment, min_size=0, max_size=3))
    mode = draw(st.sampled_from(["under", "under", "case", "near", "short", "random"]))
    if mode == "under":
        segs = prefix_segs + extra
    elif mode == "case" and prefix_segs:
        i = draw(st.integers(0, len(prefix_segs) - 1))
        segs = prefix_segs[:i] + [prefix_segs[i].swapcase()] + prefix_segs[i + 1 :] + extra
    elif mode == "near" and prefix_segs:
        segs = prefix_segs[:-1] + [prefix_segs[-1] + draw(_segment)] + extra
    elif mode == "short" and prefix_segs:
        segs = prefix_segs[:-1] + extra
    else:
        segs = draw(st.lists(_segment, min_size=0, max_size=4))

    # 注入关键字（大小写混合）
    if cfg.path_keywords and draw(st.booleans()):
        kw = draw(_mixed_case(draw(st.sampled_from(cfg.path_keywords))))
        segs = [*segs, kw.strip("/") or "kw", *draw(st.lists(_segment, max_size=1))]
        segs = [s for s in segs if s]

    # 点段
    for idx, tok in draw(
        st.lists(st.tuples(st.integers(0, 8), st.sampled_from(["..", "."])), max_size=3)
    ):
        segs.insert(min(idx, len(segs)), tok)

    # 查询串（可能含关键字）与片段
    kw_pool = list(cfg.path_keywords) or ["langchain"]
    query = draw(
        st.one_of(
            st.just(""),
            st.text("abcxyz=&_", max_size=8),
            st.builds(lambda k, v: f"{k}={v}", st.sampled_from(kw_pool), _segment),
            st.builds(lambda k: f"redirect=/{k}/page", st.sampled_from(kw_pool)),
        )
    )
    fragment = draw(
        st.one_of(st.none(), st.just(""), st.sampled_from(kw_pool), st.text("ab/c.?#", max_size=6))
    )
    return {
        "scheme": scheme,
        "host": host,
        "port": port,
        "segs": segs,
        "trailing_slash": draw(st.booleans()),
        "slash_when_empty": draw(st.booleans()),
        "query": query,
        "fragment": fragment,
    }


@st.composite
def _cases(draw: st.DrawFn) -> tuple[SiteLinkConfig, dict, bool]:
    cfg = draw(_configs())
    return cfg, draw(_url_spec(cfg)), draw(st.booleans())


# --------------------------------------------------------------------------- 属性


# Feature: knowledge-agent-app, Property 29: 首次构建链接过滤
@settings(max_examples=500, deadline=None)
@given(_cases())
def test_p29_accept_link_matches_oracle(case: tuple[SiteLinkConfig, dict, bool]) -> None:
    cfg, spec, is_entry = case
    url = _build_url(spec)
    assert accept_link(url, cfg, is_entry) is _oracle(spec, cfg, is_entry), url


# Feature: knowledge-agent-app, Property 29: 首次构建链接过滤
@settings(max_examples=300, deadline=None)
@given(_cases())
def test_p29_keywords_only_look_at_path_and_fragment_is_ignored(
    case: tuple[SiteLinkConfig, dict, bool],
) -> None:
    cfg, spec, is_entry = case
    assert accept_link(_build_url(spec), cfg, is_entry) == accept_link(
        _build_url(spec, extras=False), cfg, is_entry
    )


# Feature: knowledge-agent-app, Property 29: 首次构建链接过滤
@settings(max_examples=300, deadline=None)
@given(_cases())
def test_p29_entry_flag_only_relaxes_keyword_condition(
    case: tuple[SiteLinkConfig, dict, bool],
) -> None:
    cfg, spec, _ = case
    url = _build_url(spec)
    # 非入口通过 => 入口也通过；关键字为空时二者相同
    if accept_link(url, cfg, False):
        assert accept_link(url, cfg, True)
    if not cfg.path_keywords:
        assert accept_link(url, cfg, True) == accept_link(url, cfg, False)
    # 入口放宽仅限关键字：关闭关键字后 is_entry=False 的结果等于 is_entry=True 的结果
    no_kw = dataclasses.replace(cfg, path_keywords=())
    assert accept_link(url, no_kw, False) == accept_link(url, cfg, True)


# Feature: knowledge-agent-app, Property 29: 首次构建链接过滤
@settings(max_examples=200, deadline=None)
@given(st.text("abcxyz0189", min_size=1, max_size=6), st.booleans(), st.booleans())
def test_p29_electron_trailing_slash_and_near_prefix(suffix: str, is_entry: bool, https: bool) -> None:
    cfg = DEFAULT_SITE_CONFIGS["www.electronjs.org"]
    base = "https://www.electronjs.org/zh/docs/latest"
    assert accept_link(base, cfg, is_entry)
    assert accept_link(base + "/", cfg, is_entry)
    assert accept_link(f"{base}/{suffix}", cfg, is_entry)
    assert not accept_link(base + suffix, cfg, is_entry)  # /zh/docs/latestx
    assert not accept_link("https://www.electronjs.org/zh/docs", cfg, is_entry)
    assert not accept_link("https://www.electronjs.org/zh/docs/LATEST", cfg, is_entry)
    if not https:
        assert not accept_link(base.replace("https", "http"), cfg, is_entry)


# Feature: knowledge-agent-app, Property 29: 首次构建链接过滤
@settings(max_examples=200, deadline=None)
@given(
    st.lists(_segment, min_size=0, max_size=4),
    st.sampled_from(["langchain", "langgraph", "LangChain", "LANGGRAPH", None]),
    st.integers(0, 4),
    st.text("abxy=&", max_size=6),
)
def test_p29_langchain_requires_keyword_in_path(
    segs: list[str], kw: str | None, pos: int, junk: str
) -> None:
    cfg = DEFAULT_SITE_CONFIGS["docs.langchain.com"]
    segs = list(segs)
    if kw is not None:
        segs.insert(min(pos, len(segs)), kw)
    path = "/" + "/".join(segs)
    expected = any(k in path.lower() for k in ("langchain", "langgraph"))
    url = f"https://docs.langchain.com{path}"
    assert accept_link(url, cfg, False) is expected
    assert accept_link(url, cfg, True) is True  # 入口放宽关键字
    # 关键字只出现在查询串/片段里不算数
    assert accept_link(f"{url}?langchain=1&{junk}", cfg, False) is expected
    assert accept_link(f"{url}#langgraph", cfg, False) is expected
    # 入口 "/" 仅在 is_entry 时通过
    assert accept_link("https://docs.langchain.com/", cfg, True)
    assert not accept_link("https://docs.langchain.com/", cfg, False)
    assert not accept_link("https://docs.langchain.com/?q=langchain", cfg, False)
    assert not accept_link(url.replace("https://", "https://x."), cfg, True)


# Feature: knowledge-agent-app, Property 29: 首次构建链接过滤
@settings(max_examples=300, deadline=None)
@given(
    st.one_of(
        st.none(),
        st.integers(),
        st.binary(max_size=20),
        st.lists(st.text(max_size=5), max_size=3),
        st.text(max_size=60).filter(lambda s: re.match(r"(?i)https?://", s) is None),
        st.builds(
            lambda scheme, rest: f"{scheme}://{rest}",
            st.sampled_from(["ftp", "file", "ws", "javascript", "mailto", "data", ""]),
            st.text("abc/.:", max_size=20),
        ),
        st.builds(lambda tail: "https://cn.vuejs.org/guide/" + tail, st.text(max_size=8)).filter(
            lambda s: len(s) > 4000 or any(ord(c) < 0x20 for c in s)
        ),
        st.just("https://cn.vuejs.org/guide/" + "a" * 3000),
        st.just("https://cn.vuejs.org/guide/\x00a"),
        st.sampled_from(["https://", "http:///guide/", "https://[::1/guide/", "https://:80/guide/"]),
    ),
    st.sampled_from(sorted(DEFAULT_SITE_CONFIGS)),
    st.booleans(),
)
def test_p29_unparseable_input_returns_false_without_raising(
    url: object, host: str, is_entry: bool
) -> None:
    result = accept_link(url, DEFAULT_SITE_CONFIGS[host], is_entry)  # type: ignore[arg-type]
    assert result is False


# Feature: knowledge-agent-app, Property 29: 首次构建链接过滤
@settings(max_examples=100, deadline=None)
@given(st.text(max_size=30), st.booleans())
def test_p29_unparseable_entry_url_returns_false(entry: str, is_entry: bool) -> None:
    if re.match(r"(?i)https?://", entry):
        return
    cfg = SiteLinkConfig(entry, "/", (), 3, 100)
    assert accept_link("https://example.com/", cfg, is_entry) is False
