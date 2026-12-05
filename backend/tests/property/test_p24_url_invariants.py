"""属性测试：URL 规范化不变式与等价类（Property 24，需求 22.1）。

采用"构造法"：先生成 URL 的各组成部分（规范形态），再按随机噪声渲染成多种等价写法
（片段、跟踪参数、协议/主机大小写、默认端口、末尾斜杠、参数顺序、空参数、空 ``?``），
期望值由组成部分直接拼出，不使用被测函数作为预言。
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from app.content.url_norm import normalize_url

DEFAULT_PORTS = {"http": 80, "https": 443}

# ---------------------------------------------------------------- 基础策略

_text_chars = st.characters(blacklist_categories=("Cc", "Cs"), blacklist_characters="&#")
_seg_chars = st.characters(blacklist_categories=("Cc", "Cs"), blacklist_characters="/?#")

seg_st = st.text(alphabet=_seg_chars, min_size=0, max_size=6)
# 参数名：不含 & = #；值：不含 & #（可含 = ? /）
name_pool_st = st.one_of(
    st.text(alphabet=st.characters(blacklist_categories=("Cc", "Cs"), blacklist_characters="&=#"), max_size=6),
    st.sampled_from(["a", "b", "A", "B", "Z", "_", "id", "spm", "SPM", "ref", "fbclid", "utm", "utmx", "xutm_a"]),
)
value_st = st.text(alphabet=_text_chars, max_size=6)
label_st = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=1, max_size=8)
host_st = st.one_of(
    st.lists(label_st, min_size=1, max_size=3).map(".".join),
    st.sampled_from(["[::1]", "[2001:db8::1]"]),
)
userinfo_st = st.text(alphabet="abcXYZ019:", min_size=1, max_size=6).map(lambda s: s + "@")
tracking_name_st = st.one_of(
    st.sampled_from(["spm", "SPM", "fbclid", "From", "ref", "gclid"]),
    st.text(alphabet=st.characters(blacklist_categories=("Cc", "Cs"), blacklist_characters="&=#"), min_size=1, max_size=5),
)


@dataclass(frozen=True)
class Parts:
    """URL 的规范形态组成部分。"""

    scheme: str  # 小写
    userinfo: str  # 含结尾 @ 或空串，规范化后保持原样
    host: str  # 小写
    port: int | None  # None 表示无端口；有值时必为该协议的非默认端口
    segs: tuple[str, ...]  # 路径段，最后一段非空；为空时路径取 root
    root: str  # segs 为空时的路径："" 或 "/"
    params: tuple[tuple[str, str], ...]  # (参数名, 原始片段 name[=value])，保持输入相对顺序

    @property
    def path(self) -> str:
        return "/" + "/".join(self.segs) if self.segs else self.root


def canonical(parts: Parts, query_override: tuple[tuple[str, str], ...] | None = None) -> str:
    """直接由组成部分拼出规范化 URL（构造法预言：参数按名称稳定排序）。"""
    params = parts.params if query_override is None else query_override
    ordered = sorted(params, key=lambda item: item[0])
    port = f":{parts.port}" if parts.port is not None else ""
    query = "?" + "&".join(piece for _, piece in ordered) if ordered else ""
    return f"{parts.scheme}://{parts.userinfo}{parts.host}{port}{parts.path}{query}"


# ---------------------------------------------------------------- 生成函数


def draw_tracking(draw) -> tuple[list[str] | None, frozenset[str]]:
    """返回 (传给 normalize_url 的跟踪参数列表, 实际生效的小写名称集合)。"""
    arg = draw(st.one_of(st.none(), st.lists(tracking_name_st, max_size=4)))
    effective = frozenset({"spm"}) if arg is None else frozenset(n.lower() for n in arg)
    return arg, effective


def draw_kept_param(draw, effective: frozenset[str]) -> tuple[str, str]:
    name = draw(name_pool_st)
    lowered = name.lower()
    assume(not lowered.startswith("utm_") and lowered not in effective)
    if name == "":
        value: str | None = draw(value_st)  # 空名参数必须有值，否则成为空参数
    else:
        value = draw(st.one_of(st.none(), value_st))
    return name, name if value is None else f"{name}={value}"


def draw_parts(draw, effective: frozenset[str], *, min_segs: int = 0, min_params: int = 0) -> Parts:
    scheme = draw(st.sampled_from(["http", "https"]))
    port_choice = draw(
        st.one_of(
            st.none(),
            st.sampled_from([80, 443, 8080]),
            st.integers(min_value=1, max_value=65535),
        )
    )
    port = port_choice if port_choice != DEFAULT_PORTS[scheme] else None
    if min_segs or draw(st.booleans()):
        segs = tuple(draw(st.lists(seg_st, min_size=max(1, min_segs), max_size=4)))
        assume(segs[-1] != "")
        root = ""
    else:
        segs = ()
        root = draw(st.sampled_from(["", "/"]))
    params = tuple(draw_kept_param(draw, effective) for _ in range(draw(st.integers(min_params, 5))))
    return Parts(
        scheme=scheme,
        userinfo=draw(st.one_of(st.just(""), userinfo_st)),
        host=draw(host_st),
        port=port,
        segs=segs,
        root=root,
        params=params,
    )


def case_variant(draw, text: str) -> str:
    """随机改变 ASCII 字母的大小写，非 ASCII 字符保持不变。"""
    mask = draw(st.lists(st.booleans(), min_size=len(text), max_size=len(text)))
    return "".join(c.upper() if (m and c.isascii()) else c for c, m in zip(text, mask))


def draw_dropped_piece(draw, arg: list[str] | None, effective: frozenset[str]) -> str:
    """生成一个应被去除的参数片段：utm_* 或跟踪参数（随机大小写，可带值）。"""
    if effective and draw(st.booleans()):
        base_name = draw(st.sampled_from(sorted(effective)))
        name = case_variant(draw, base_name)
    else:
        name = case_variant(draw, "utm_") + draw(
            st.text(alphabet=st.characters(blacklist_categories=("Cc", "Cs"), blacklist_characters="&=#"), max_size=4)
        )
    value = draw(st.one_of(st.none(), value_st))
    return name if value is None else f"{name}={value}"


def render_noisy(draw, parts: Parts, arg: list[str] | None, effective: frozenset[str]) -> str:
    """把组成部分渲染为带噪声的等价 URL（仅使用需求 22.1 允许的差异维度）。"""
    scheme = case_variant(draw, parts.scheme)
    host = case_variant(draw, parts.host)
    if parts.port is not None:
        port = f":{parts.port}"
    else:
        port = f":{DEFAULT_PORTS[parts.scheme]}" if draw(st.booleans()) else ""
    path = parts.path
    if parts.segs:
        path += "/" * draw(st.integers(0, 3))

    # 同名参数相对顺序不变、不同名参数任意交错
    queues: dict[str, deque[str]] = defaultdict(deque)
    for name, piece in parts.params:
        queues[name].append(piece)
    perm = draw(st.permutations(range(len(parts.params))))
    pieces = [queues[parts.params[i][0]].popleft() for i in perm]
    for _ in range(draw(st.integers(0, 3))):
        pieces.insert(draw(st.integers(0, len(pieces))), draw_dropped_piece(draw, arg, effective))
    for _ in range(draw(st.integers(0, 2))):
        pieces.insert(draw(st.integers(0, len(pieces))), "")  # 空参数

    if pieces:
        query = "?" + "&".join(pieces)
    else:
        query = "?" if draw(st.booleans()) else ""  # 无参数的裸 ?
    fragment = "#" + draw(st.text(alphabet=st.characters(blacklist_categories=("Cc", "Cs")), max_size=8)) if draw(st.booleans()) else ""
    return f"{scheme}://{parts.userinfo}{host}{port}{path}{query}{fragment}"


def norm(url: str, arg: list[str] | None) -> str:
    result = normalize_url(url, arg)
    assert result.valid, f"合法 URL 被判为非法: {url!r} ({result.detail})"
    assert result.url is not None
    return result.url


# ---------------------------------------------------------------- 属性测试


# Feature: knowledge-agent-app, Property 24: URL 规范化不变式与等价类
# Validates: Requirements 22.1 (a)-(g)：规范化结果满足全部不变式，且路径与参数值逐字符保持
@settings(max_examples=200, deadline=None)
@given(st.data())
def test_p24_normalized_url_invariants(data):
    arg, effective = draw_tracking(data.draw)
    parts = draw_parts(data.draw, effective)
    url = render_noisy(data.draw, parts, arg, effective)
    out = norm(url, arg)

    # (a) 不含片段标识
    assert "#" not in out

    scheme, sep, rest = out.partition("://")
    assert sep == "://"
    # (c) 协议小写
    assert scheme == scheme.lower() and scheme in DEFAULT_PORTS
    cut = min((i for i in (rest.find("/"), rest.find("?")) if i >= 0), default=len(rest))
    authority, path_query = rest[:cut], rest[cut:]
    hostport = authority.rpartition("@")[2]
    # (c) 主机名小写
    assert hostport == hostport.lower()
    # (d) 默认端口去除，非默认端口保留
    assert not hostport.endswith(f":{DEFAULT_PORTS[scheme]}")
    if parts.port is not None:
        assert hostport == f"{parts.host}:{parts.port}"
    else:
        assert hostport == parts.host
    assert authority == parts.userinfo + hostport  # 用户信息保持原样

    path, has_q, query = path_query.partition("?")
    # (e) 非根路径无末尾 /；路径逐字符保持原样
    if path != "/":
        assert not path.endswith("/")
    assert path == parts.path

    # (g) 无参数时不含 ?（路径与片段已不含 ?，故整串不含 ?）
    if not parts.params:
        assert "?" not in out
        assert has_q == ""
        return
    assert has_q == "?"

    pieces = query.split("&")
    assert all(p != "" for p in pieces)  # 空参数被去除
    names = [p.split("=", 1)[0] for p in pieces]
    # (b) 无 utm_* 与跟踪参数
    assert all(not n.lower().startswith("utm_") and n.lower() not in effective for n in names)
    # (f) 按参数名码点升序
    assert all(a <= b for a, b in zip(names, names[1:]))
    # (f) 同名参数保持相对顺序，参数值逐字符保持原样
    expected_by_name: dict[str, list[str]] = defaultdict(list)
    for name, piece in parts.params:
        expected_by_name[name].append(piece)
    actual_by_name: dict[str, list[str]] = defaultdict(list)
    for name, piece in zip(names, pieces):
        actual_by_name[name].append(piece)
    assert dict(actual_by_name) == dict(expected_by_name)
    # 整体与构造出的规范形态一致
    assert out == canonical(parts)


# Feature: knowledge-agent-app, Property 24: URL 规范化不变式与等价类
# Validates: Requirements 22.1：仅在允许的维度上不同的两个 URL 规范化结果相同
@settings(max_examples=200, deadline=None)
@given(st.data())
def test_p24_equivalent_urls_normalize_equal(data):
    arg, effective = draw_tracking(data.draw)
    parts = draw_parts(data.draw, effective)
    url_a = render_noisy(data.draw, parts, arg, effective)
    url_b = render_noisy(data.draw, parts, arg, effective)
    out_a, out_b = norm(url_a, arg), norm(url_b, arg)
    assert out_a == out_b
    assert out_a == canonical(parts)


# Feature: knowledge-agent-app, Property 24: URL 规范化不变式与等价类
# Validates: Requirements 22.1：路径不同则规范化结果不同
@settings(max_examples=100, deadline=None)
@given(st.data())
def test_p24_different_path_normalizes_differently(data):
    arg, effective = draw_tracking(data.draw)
    parts = draw_parts(data.draw, effective, min_segs=1)
    idx = data.draw(st.integers(0, len(parts.segs) - 1))
    new_seg = data.draw(seg_st)
    assume(new_seg != parts.segs[idx])
    if idx == len(parts.segs) - 1:
        assume(new_seg != "")
    segs = parts.segs[:idx] + (new_seg,) + parts.segs[idx + 1 :]
    other = replace(parts, segs=segs)
    assert norm(render_noisy(data.draw, parts, arg, effective), arg) != norm(
        render_noisy(data.draw, other, arg, effective), arg
    )


# Feature: knowledge-agent-app, Property 24: URL 规范化不变式与等价类
# Validates: Requirements 22.1：参数值不同则规范化结果不同
@settings(max_examples=100, deadline=None)
@given(st.data())
def test_p24_different_param_value_normalizes_differently(data):
    arg, effective = draw_tracking(data.draw)
    parts = draw_parts(data.draw, effective, min_params=1)
    idx = data.draw(st.integers(0, len(parts.params) - 1))
    name, old_piece = parts.params[idx]
    new_piece = f"{name}={data.draw(value_st)}"
    assume(new_piece != old_piece)
    params = parts.params[:idx] + ((name, new_piece),) + parts.params[idx + 1 :]
    other = replace(parts, params=params)
    assert norm(render_noisy(data.draw, parts, arg, effective), arg) != norm(
        render_noisy(data.draw, other, arg, effective), arg
    )


# Feature: knowledge-agent-app, Property 24: URL 规范化不变式与等价类
# Validates: Requirements 22.1：非默认端口不同（含有/无）则规范化结果不同
@settings(max_examples=100, deadline=None)
@given(st.data())
def test_p24_different_nondefault_port_normalizes_differently(data):
    arg, effective = draw_tracking(data.draw)
    parts = draw_parts(data.draw, effective)
    new_port = data.draw(
        st.one_of(st.none(), st.sampled_from([80, 443, 8080]), st.integers(min_value=1, max_value=65535))
    )
    if new_port == DEFAULT_PORTS[parts.scheme]:
        new_port = None
    assume(new_port != parts.port)
    other = replace(parts, port=new_port)
    assert norm(render_noisy(data.draw, parts, arg, effective), arg) != norm(
        render_noisy(data.draw, other, arg, effective), arg
    )


# Feature: knowledge-agent-app, Property 24: URL 规范化不变式与等价类
# Validates: Requirements 22.1：同名参数相对顺序不同则规范化结果不同
@settings(max_examples=100, deadline=None)
@given(st.data())
def test_p24_same_name_param_order_normalizes_differently(data):
    arg, effective = draw_tracking(data.draw)
    parts = draw_parts(data.draw, effective)
    name, _ = draw_kept_param(data.draw, effective)
    v1, v2 = data.draw(value_st), data.draw(value_st)
    assume(v1 != v2)
    p1, p2 = (name, f"{name}={v1}"), (name, f"{name}={v2}")
    # 在其余参数的两处随机位置放入 p1、p2，另一侧交换二者的位置
    first = data.draw(st.integers(0, len(parts.params)))
    second = data.draw(st.integers(first, len(parts.params)))
    head, middle, tail = parts.params[:first], parts.params[first:second], parts.params[second:]
    base = replace(parts, params=head + (p1,) + middle + (p2,) + tail)
    swapped = replace(parts, params=head + (p2,) + middle + (p1,) + tail)
    # 交换两个不同元素后，该名称下的相对顺序必然改变
    assert norm(render_noisy(data.draw, base, arg, effective), arg) != norm(
        render_noisy(data.draw, swapped, arg, effective), arg
    )
