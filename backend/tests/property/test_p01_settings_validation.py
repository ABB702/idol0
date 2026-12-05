"""属性 1：设置校验与存取往返（任务 2.4）。

**Validates: Requirements 2.1, 2.3, 2.4, 7.5, 9.8, 12.3, 22.11**

被测对象：``app.settings.schema`` 的 ``apply_update`` / ``Settings.to_storage_dict`` /
``Settings.from_storage_dict``。预期结果由本文件内独立的"取值范围表"和预言函数给出，
不复用被测代码的常量或校验函数。

覆盖：
- 合法请求被接受，存储字典与提交值一致，且经 JSON 往返读回后与保存值相等；
- 任一字段违规则整份请求被拒绝，返回全部违规字段（不多不少），已存配置逐字段不变；
- 各取值范围的边界：DeepSeek 字段长度、URL 协议、切分三元组及相互关系、N / K、
  rerank 阈值、相似度阈值两位小数、噪声短语 / 跟踪参数上限、站点配置、调度时间。
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.settings.schema import Settings, apply_update

# --------------------------------------------------------------------------- 预期取值范围（来自需求文档）

KEY = "sk-current-key-9876"

# 需求 12.3：docs.langchain.com 的最大抓取页面数为 1~200，其余站点为 1~5000
SITE_CAPS = {
    "cn.vuejs.org": 5000,
    "reactjs.p2hp.com": 5000,
    "www.electronjs.org": 5000,
    "uniapp.dcloud.net.cn": 5000,
    "docs.langchain.com": 200,
}
SECTIONS = ("deepseek", "chunking", "retrieval", "initial_build", "cleaning", "schedule", "ui")

PBT_SETTINGS = settings(
    max_examples=150,
    deadline=None,
    suppress_health_check=[
        HealthCheck.too_slow,
        HealthCheck.data_too_large,
        HealthCheck.large_base_example,
        HealthCheck.filter_too_much,
    ],
)

BASE = apply_update(Settings(), {"deepseek": {"api_key": KEY}})[0]


# --------------------------------------------------------------------------- 通用工具


@dataclass(frozen=True)
class Case:
    """单个字段的一次取值：提交值、预期违规路径、合法时预期的存储值。"""

    value: Any
    errors: tuple[str, ...] = ()
    stored: Any = None


@dataclass(frozen=True)
class FieldSpec:
    name: str
    req_path: tuple[str, ...]
    storage_path: tuple[str, ...] | None  # None 表示不进入存储字典（API Key）
    valid: st.SearchStrategy[Case]
    invalid: st.SearchStrategy[Case]


def set_path(d: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value


def is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


_ALPHA = st.sampled_from(
    list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_./:")
    + ["中", "文", "é", "😀", "ß"]
)
_PAD = st.text(alphabet=" \t\n\u3000", max_size=3)
_WRONG_TYPES = [None, True, False, 0, 1, 3.5, [], {}, ["a"]]


def fixed_len(n: int) -> st.SearchStrategy[str]:
    """长度（Unicode 码点数）恰为 n、不含空白的字符串。"""
    if n == 0:
        return st.just("")
    if n <= 40:
        return st.text(_ALPHA, min_size=n, max_size=n)
    return st.builds(lambda head, ch: (head + ch * n)[:n], st.text(_ALPHA, max_size=16), _ALPHA)


def lengths(lo: int, hi: int) -> st.SearchStrategy[int]:
    """偏向边界的长度。"""
    return st.one_of(st.sampled_from(sorted({lo, lo + 1, hi - 1, hi})), st.integers(lo, hi))


def pad_around(s: str) -> st.SearchStrategy[str]:
    return st.builds(lambda a, b: a + s + b, _PAD, _PAD)


# --------------------------------------------------------------------------- 各类字段的取值策略


def str_field(path: str, hi: int) -> tuple[st.SearchStrategy[Case], st.SearchStrategy[Case]]:
    """必填字符串：去首尾空白后长度 1~hi。"""
    valid = (
        lengths(1, hi).flatmap(fixed_len).flatmap(pad_around).map(lambda v: Case(v, (), v.strip()))
    )
    blank = st.text(alphabet=" \t\n\u3000", max_size=5).map(lambda v: Case(v, (path,)))
    too_long = (
        st.integers(hi + 1, hi + 5)
        .flatmap(fixed_len)
        .flatmap(pad_around)
        .map(lambda v: Case(v, (path,)))
    )
    wrong = st.sampled_from(_WRONG_TYPES).map(lambda v: Case(v, (path,)))
    return valid, st.one_of(blank, too_long, wrong)


def _url_of_len(n: int) -> str:
    base = "https://example.com/"
    return base + "a" * (n - len(base))


_HOSTS = st.one_of(
    st.lists(
        st.text("abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=8),
        min_size=1,
        max_size=3,
    ).map(".".join),
    st.sampled_from(["localhost", "127.0.0.1", "[::1]"]),
)
_BAD_URLS = [
    "", "   ", "example.com", "//example.com", "ftp://example.com", "ws://example.com",
    "file:///etc/passwd", "javascript:alert(1)", "https://", "http://", "https:/example.com",
    "https://exa mple.com", "https:// example.com", "https://example.com/a b",
    "https://example.com:99999", "https://example.com:abc", "http://[::1",
    "https://exa\tmple.com", "https://\nexample.com",
]


def url_field(path: str) -> tuple[st.SearchStrategy[Case], st.SearchStrategy[Case]]:
    """API Base URL：http / https 开头的合法 URL，去空白后长度 ≤ 2048。"""
    natural = st.builds(
        lambda s, h, p, q: f"{s}://{h}{p}{q}",
        st.sampled_from(["http", "https", "HTTP", "HtTpS"]),
        _HOSTS,
        st.one_of(st.just(""), st.integers(1, 65535).map(lambda p: f":{p}")),
        st.one_of(st.just(""), st.text("abc/-_?=&%", max_size=20).map(lambda t: "/" + t)),
    )
    valid = (
        st.one_of(natural, st.sampled_from([100, 2047, 2048]).map(_url_of_len))
        .flatmap(pad_around)
        .map(lambda v: Case(v, (), v.strip()))
    )
    bad_scheme = st.builds(
        lambda s, h: f"{s}://{h}",
        st.sampled_from(["ftp", "ws", "ssh", "gopher", "tcp", "mailto"]),
        _HOSTS,
    )
    too_long = st.sampled_from([2049, 2100]).map(_url_of_len)
    invalid = st.one_of(st.sampled_from(_BAD_URLS), bad_scheme, too_long).map(
        lambda v: Case(v, (path,))
    ) | st.sampled_from(_WRONG_TYPES).map(lambda v: Case(v, (path,)))
    return valid, invalid


def int_field(path: str, lo: int, hi: int) -> tuple[st.SearchStrategy[Case], st.SearchStrategy[Case]]:
    """整数字段：只接受 lo~hi 的 int（拒绝 bool 与浮点数）。"""
    valid = st.one_of(
        st.sampled_from(sorted({lo, hi, lo + 1, hi - 1})), st.integers(lo, hi)
    ).map(lambda v: Case(v, (), v))
    out_of_range = st.one_of(
        st.sampled_from([lo - 1, hi + 1]),
        st.integers(max_value=lo - 1),
        st.integers(min_value=hi + 1),
    )
    wrong = st.sampled_from(
        [True, False, float(lo), float(hi), 1.5, "5", None, [], {}, str(lo)]
    )
    return valid, st.one_of(out_of_range, wrong).map(lambda v: Case(v, (path,)))


def rerank_threshold_field(path: str) -> tuple[st.SearchStrategy[Case], st.SearchStrategy[Case]]:
    """rerank 最低分阈值：None（未配置）或 0.00~1.00 的数值。"""
    valid = st.one_of(
        st.just(None), st.sampled_from([0, 1, 0.0, 1.0]), st.floats(0.0, 1.0)
    ).map(lambda v: Case(v, (), None if v is None else float(v)))
    outside = st.one_of(
        st.sampled_from([-0.01, 1.01, 2, -1]),
        st.floats(allow_nan=False, allow_infinity=False).filter(lambda x: x < 0 or x > 1),
    )
    wrong = st.sampled_from(
        [float("nan"), float("inf"), float("-inf"), "0.5", True, False, [], {}]
    )
    return valid, st.one_of(outside, wrong).map(lambda v: Case(v, (path,)))


def _similarity_forms(k: int) -> list[Any]:
    forms: list[Any] = [k / 100, Decimal(f"{k // 100}.{k % 100:02d}")]
    if k == 100:
        forms.append(1)
    return forms


def similarity_field(path: str) -> tuple[st.SearchStrategy[Case], st.SearchStrategy[Case]]:
    """相似度阈值：0.50~1.00 的数值，最多两位小数。"""
    ks = st.one_of(st.sampled_from([50, 51, 99, 100]), st.integers(50, 100))
    valid = ks.flatmap(
        lambda k: st.sampled_from(_similarity_forms(k)).map(lambda v: Case(v, (), k / 100))
    )
    below = st.one_of(st.sampled_from([0.49, 0.4999, 0.0, -1, 0]), st.floats(-10, 0.49))
    above = st.one_of(
        st.sampled_from([1.01, 1.0000000000000002, 2, 100]),
        st.floats(min_value=1.0, max_value=1e6, exclude_min=True),
    )
    # 范围内但小数位数超过两位（3 位或 4 位，末位非 0）
    too_precise = st.sampled_from([3, 4]).flatmap(
        lambda d: st.integers(5 * 10 ** (d - 1) + 1, 10**d - 1)
        .filter(lambda x: x % 10 != 0)
        .map(lambda x: x / 10**d)
    )
    wrong = st.sampled_from(
        ["0.9", "", None, True, False, [], float("nan"), float("inf"), float("-inf")]
    )
    return valid, st.one_of(below, above, too_precise, wrong).map(lambda v: Case(v, (path,)))


def str_list_field(
    path: str, max_items: int, max_len: int
) -> tuple[st.SearchStrategy[Case], st.SearchStrategy[Case]]:
    """字符串列表：最多 max_items 条，每条去空白后长度 1~max_len。"""
    item_ok = lengths(1, max_len).flatmap(fixed_len).flatmap(pad_around)
    pool = st.lists(item_ok, min_size=1, max_size=4)

    def cycle(items: list[str], n: int) -> list[str]:
        return [items[i % len(items)] for i in range(n)]

    sizes_ok = st.one_of(
        st.sampled_from([0, 1, max_items - 1, max_items]), st.integers(0, min(max_items, 8))
    )
    valid = st.builds(cycle, pool, sizes_ok).map(
        lambda v: Case(v, (), [s.strip() for s in v])
    )

    too_many = st.builds(cycle, pool, st.sampled_from([max_items + 1, max_items + 2, max_items + 50])).map(
        lambda v: Case(v, (path,))
    )

    bad_item = st.one_of(
        st.sampled_from(["", " ", "\t\n", "\u3000"]),
        st.integers(max_len + 1, max_len + 3).flatmap(fixed_len).flatmap(pad_around),
        st.sampled_from([None, 5, True, ["a"]]),
    )

    @st.composite
    def with_bad_items(draw: Any) -> Case:
        n = draw(st.integers(1, 6))
        items: list[Any] = draw(st.builds(cycle, pool, st.just(n)))
        idx = draw(st.sets(st.integers(0, n - 1), min_size=1))
        for i in idx:
            items[i] = draw(bad_item)
        return Case(items, tuple(f"{path}[{i}]" for i in sorted(idx)))

    wrong_container = st.sampled_from(["abc", "", None, 5, 1.5, True, {"a": 1}, b"abc"]).map(
        lambda v: Case(v, (path,))
    )
    return valid, st.one_of(too_many, with_bad_items(), wrong_container)


def path_prefix_field(path: str) -> tuple[st.SearchStrategy[Case], st.SearchStrategy[Case]]:
    """站点路径前缀：以 / 开头，去空白后长度 1~2048。"""
    valid = (
        lengths(0, 2047)
        .flatmap(fixed_len)
        .map(lambda t: "/" + t)
        .flatmap(pad_around)
        .map(lambda v: Case(v, (), v.strip()))
    )
    no_slash = st.integers(0, 20).flatmap(fixed_len).map(lambda t: "x" + t).flatmap(pad_around)
    too_long = fixed_len(2048).map(lambda t: "/" + t)
    blank = st.sampled_from(["", " ", "\t"])
    wrong = st.sampled_from(_WRONG_TYPES)
    return valid, st.one_of(no_slash, too_long, blank, wrong).map(lambda v: Case(v, (path,)))


def bool_field(path: str) -> tuple[st.SearchStrategy[Case], st.SearchStrategy[Case]]:
    valid = st.booleans().map(lambda v: Case(v, (), v))
    wrong = st.sampled_from([0, 1, "true", "", None, [], 1.0])
    return valid, wrong.map(lambda v: Case(v, (path,)))


def time_ok(s: Any) -> bool:
    """调度时间预言：HH:MM，00:00~23:59，数字仅限 ASCII。"""
    return (
        isinstance(s, str)
        and re.fullmatch(r"[0-9]{2}:[0-9]{2}", s) is not None
        and int(s[:2]) <= 23
        and int(s[3:]) <= 59
    )


def schedule_field(path: str) -> tuple[st.SearchStrategy[Case], st.SearchStrategy[Case]]:
    valid = st.one_of(
        st.sampled_from(["00:00", "23:59", "09:00"]),
        st.builds(lambda h, m: f"{h:02d}:{m:02d}", st.integers(0, 23), st.integers(0, 59)),
    ).map(lambda v: Case(v, (), v))
    structured = st.sampled_from(
        [
            "24:00", "23:60", "9:00", "09:0", "0900", "09-00", "09:00:00", " 09:00", "09:00 ",
            "09:00\n", "", "ab:cd", "٠٩:٠٠", "99:99", "-1:00",
        ]
    )
    hhmm = st.builds(
        lambda h, m: f"{h:02d}:{m:02d}",
        st.integers(0, 99),
        st.integers(0, 99),
    ).filter(lambda s: not time_ok(s))
    random_text = st.text(max_size=8).filter(lambda s: not time_ok(s))
    wrong = st.sampled_from([None, 900, 9.0, True, [], {}])
    return valid, st.one_of(structured, hhmm, random_text, wrong).map(lambda v: Case(v, (path,)))


# --------------------------------------------------------------------------- 切分三元组

CH_PARENT, CH_CHILD = (500, 8000), (100, 2000)


def chunk_errors(p: Any, c: Any, o: Any) -> set[str]:
    """切分配置预言：parent 500~8000、child 100~2000、child < parent、0 ≤ overlap ≤ child 的 50%。

    child 本身不合法时，重叠上限没有意义，生成器保证此时 overlap 取 0 或类型 / 符号错误的值。
    """
    errs: set[str] = set()
    p_ok = is_int(p) and CH_PARENT[0] <= p <= CH_PARENT[1]
    c_ok = is_int(c) and CH_CHILD[0] <= c <= CH_CHILD[1]
    if not p_ok:
        errs.add("chunking.parent_max")
    if not c_ok:
        errs.add("chunking.child_max")
    if p_ok and c_ok and c >= p:
        errs.add("chunking.child_max")
    if not is_int(o) or o < 0 or (c_ok and o > c // 2):
        errs.add("chunking.overlap")
    return errs


_WRONG_INTS = [True, False, 1.5, 300.0, "300", None, [], {}]


def plain_parent() -> st.SearchStrategy[Any]:
    return st.one_of(
        st.sampled_from([500, 501, 8000, 7999, 499, 8001, 0, -1]),
        st.integers(500, 8000),
        st.integers(-5, 20000),
        st.sampled_from(_WRONG_INTS),
    )


def plain_child() -> st.SearchStrategy[Any]:
    return st.one_of(
        st.sampled_from([100, 101, 2000, 1999, 99, 2001, 0, -1]),
        st.integers(100, 2000),
        st.integers(-5, 5000),
        st.sampled_from(_WRONG_INTS),
    )


def plain_overlap(c: Any) -> st.SearchStrategy[Any]:
    """与 child 取值相容的 overlap 候选；child 不合法时只给不会触发"上限歧义"的值。"""
    if is_int(c) and CH_CHILD[0] <= c <= CH_CHILD[1]:
        return st.one_of(
            st.sampled_from([0, c // 2, c // 2 + 1, -1]),
            st.integers(0, c // 2),
            st.integers(c // 2 + 1, 5000),
            st.integers(-5, -1),
            st.sampled_from(_WRONG_INTS),
        )
    return st.sampled_from([0, -1, 1.5, True, "5", None])


@st.composite
def chunk_triples(draw: Any) -> dict[str, Any]:
    p = draw(plain_parent())
    c = draw(plain_child())
    o = draw(plain_overlap(c))
    return {"parent_max": p, "child_max": c, "overlap": o}


@st.composite
def valid_chunk_triples(draw: Any) -> dict[str, int]:
    p = draw(st.one_of(st.sampled_from([500, 501, 8000]), st.integers(500, 8000)))
    c_hi = min(2000, p - 1)
    c = draw(st.one_of(st.just(100), st.just(c_hi), st.integers(100, c_hi)))
    o = draw(st.one_of(st.just(0), st.just(c // 2), st.integers(0, c // 2)))
    return {"parent_max": p, "child_max": c, "overlap": o}


@st.composite
def relation_violating_triples(draw: Any) -> dict[str, int]:
    """parent、child 各自在范围内但 child ≥ parent。"""
    p = draw(st.integers(500, 2000))
    c = draw(st.one_of(st.just(p), st.integers(p, 2000)))
    return {"parent_max": p, "child_max": c, "overlap": draw(st.integers(0, c // 2))}


def _triple_case(t: dict[str, Any]) -> Case:
    return Case(t, tuple(sorted(chunk_errors(t["parent_max"], t["child_max"], t["overlap"]))), dict(t))


CHUNKING_VALID = valid_chunk_triples().map(_triple_case)
CHUNKING_INVALID = st.one_of(
    chunk_triples().map(_triple_case).filter(lambda c: bool(c.errors)),
    relation_violating_triples().map(_triple_case),
)


# --------------------------------------------------------------------------- 字段总表


def _build_specs() -> list[FieldSpec]:
    specs: list[FieldSpec] = []

    def add(name: str, req_path: tuple[str, ...], storage: tuple[str, ...] | None,
            pair: tuple[st.SearchStrategy[Case], st.SearchStrategy[Case]]) -> None:
        specs.append(FieldSpec(name, req_path, storage, pair[0], pair[1]))

    add("deepseek.api_key", ("deepseek", "api_key"), None, str_field("deepseek.api_key", 256))
    add("deepseek.base_url", ("deepseek", "base_url"), ("deepseek", "base_url"),
        url_field("deepseek.base_url"))
    add("deepseek.model", ("deepseek", "model"), ("deepseek", "model"),
        str_field("deepseek.model", 128))
    specs.append(FieldSpec("chunking", ("chunking",), ("chunking",), CHUNKING_VALID, CHUNKING_INVALID))
    for f, lo, hi in [("top_n", 1, 100), ("top_k", 1, 20), ("context_char_budget", 8000, 200000)]:
        add(f"retrieval.{f}", ("retrieval", f), ("retrieval", f), int_field(f"retrieval.{f}", lo, hi))
    add("retrieval.rerank_threshold", ("retrieval", "rerank_threshold"),
        ("retrieval", "rerank_threshold"), rerank_threshold_field("retrieval.rerank_threshold"))
    for host, cap in SITE_CAPS.items():
        base = f"initial_build.sites[{host}]"
        rp = ("initial_build", "sites", host)
        add(f"{base}.path_prefix", rp + ("path_prefix",), rp + ("path_prefix",),
            path_prefix_field(f"{base}.path_prefix"))
        add(f"{base}.path_keywords", rp + ("path_keywords",), rp + ("path_keywords",),
            str_list_field(f"{base}.path_keywords", 20, 64))
        add(f"{base}.max_depth", rp + ("max_depth",), rp + ("max_depth",),
            int_field(f"{base}.max_depth", 0, 10))
        add(f"{base}.max_pages", rp + ("max_pages",), rp + ("max_pages",),
            int_field(f"{base}.max_pages", 1, cap))
    add("cleaning.similarity_threshold", ("cleaning", "similarity_threshold"),
        ("cleaning", "similarity_threshold"), similarity_field("cleaning.similarity_threshold"))
    add("cleaning.noise_phrases", ("cleaning", "noise_phrases"), ("cleaning", "noise_phrases"),
        str_list_field("cleaning.noise_phrases", 200, 100))
    add("cleaning.tracking_params", ("cleaning", "tracking_params"), ("cleaning", "tracking_params"),
        str_list_field("cleaning.tracking_params", 100, 64))
    add("schedule.time", ("schedule", "time"), ("schedule", "time"), schedule_field("schedule.time"))
    add("ui.debug_display", ("ui", "debug_display"), ("ui", "debug_display"),
        bool_field("ui.debug_display"))
    return specs


SPECS = _build_specs()
_NAMES = [s.name for s in SPECS]


# --------------------------------------------------------------------------- 请求生成

_IDENT = st.text("abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=8)


@dataclass(frozen=True)
class Draw:
    request: dict[str, Any]
    errors: frozenset[str]
    overrides: tuple[tuple[FieldSpec, Any], ...]


@st.composite
def unknown_extras(draw: Any, min_size: int) -> list[tuple[tuple[str, ...], str]]:
    """未知字段：(请求路径, 预期违规路径)。"""
    kinds = st.one_of(
        _IDENT.map(lambda t: (("zz_" + t,), "zz_" + t)),
        st.builds(
            lambda sec, t: ((sec, "zz_" + t), f"{sec}.zz_{t}"),
            st.sampled_from([s for s in SECTIONS if s != "initial_build"] + ["initial_build"]),
            _IDENT,
        ),
        _IDENT.map(lambda t: (("initial_build", "sites", "zz-" + t + ".example"),
                              f"initial_build.sites[zz-{t}.example]")),
    )
    return draw(st.lists(kinds, min_size=min_size, max_size=2))


@st.composite
def drawn_requests(draw: Any, with_errors: bool) -> Draw:
    bad = draw(st.sets(st.sampled_from(_NAMES), min_size=0, max_size=8)) if with_errors else set()
    extras = draw(unknown_extras(0 if bad else 1)) if with_errors else []
    request: dict[str, Any] = {}
    errors: set[str] = set()
    overrides: list[tuple[FieldSpec, Any]] = []
    for spec in SPECS:
        is_bad = spec.name in bad
        if not is_bad and not draw(st.booleans()):
            continue
        case = draw(spec.invalid if is_bad else spec.valid)
        assert bool(case.errors) == is_bad
        set_path(request, spec.req_path, case.value)
        errors.update(case.errors)
        if not case.errors:
            overrides.append((spec, case.stored))
    for req_path, err in extras:
        if req_path[0] == "initial_build" and len(req_path) == 3:
            request.setdefault("initial_build", {}).setdefault("sites", {})[req_path[2]] = {}
        else:
            node = request
            for k in req_path[:-1]:
                node = node.setdefault(k, {})
            node[req_path[-1]] = 1
        errors.add(err)
    return Draw(copy.deepcopy(request), frozenset(errors), tuple(overrides))


VALID_REQUESTS = drawn_requests(with_errors=False)
INVALID_REQUESTS = drawn_requests(with_errors=True)


def _accepted(cur: Settings, req: dict[str, Any]) -> Settings:
    new, errs = apply_update(cur, req)
    assert errs == [], errs
    return new


# 已存配置：默认配置，或在默认配置上叠加一份合法请求后的任意合法状态
CURRENT_SETTINGS = st.one_of(
    st.just(BASE), VALID_REQUESTS.map(lambda d: _accepted(BASE, copy.deepcopy(d.request)))
)


# --------------------------------------------------------------------------- 属性测试


# Feature: knowledge-agent-app, Property 1: 设置校验与存取往返
@PBT_SETTINGS
@given(cur=CURRENT_SETTINGS, drawn=VALID_REQUESTS)
def test_valid_request_is_accepted_and_roundtrips(cur: Settings, drawn: Draw) -> None:
    """合法请求被接受；保存后读回的非密钥配置与提交值一致；读回值再次提交仍被接受。"""
    before = copy.deepcopy(cur.to_storage_dict())
    snapshot = copy.deepcopy(drawn.request)

    new, errs = apply_update(cur, drawn.request)

    assert errs == []
    assert drawn.request == snapshot  # 请求对象不被修改
    assert cur.to_storage_dict() == before  # 原设置对象不被修改

    expected = copy.deepcopy(before)
    expected_key = cur.deepseek.api_key
    for spec, stored in drawn.overrides:
        if spec.storage_path is None:
            expected_key = stored
        else:
            set_path(expected, spec.storage_path, copy.deepcopy(stored))
    stored_dict = new.to_storage_dict()
    assert stored_dict == expected
    assert new.deepseek.api_key == expected_key
    assert "api_key" not in stored_dict["deepseek"]  # 密钥不进入明文存储

    # 存取往返：to_storage_dict → JSON → from_storage_dict
    wire = json.loads(json.dumps(stored_dict))
    reloaded = Settings.from_storage_dict(wire, api_key=new.deepseek.api_key)
    assert reloaded == new
    assert reloaded.to_storage_dict() == stored_dict

    # 把读回的配置原样再提交：被接受且结果不变
    again, errs2 = apply_update(reloaded, copy.deepcopy(wire))
    assert errs2 == []
    assert again == new


# Feature: knowledge-agent-app, Property 1: 设置校验与存取往返
@PBT_SETTINGS
@given(cur=CURRENT_SETTINGS, drawn=INVALID_REQUESTS)
def test_invalid_request_rejected_with_all_violations_and_store_unchanged(
    cur: Settings, drawn: Draw
) -> None:
    """只要有一个字段违规：整份请求被拒绝，错误恰好指明全部违规字段，已存配置逐字段不变。"""
    assert drawn.errors  # 生成器保证至少一个违规
    before = copy.deepcopy(cur.to_storage_dict())
    key_before = cur.deepseek.api_key
    snapshot = copy.deepcopy(drawn.request)

    result, errs = apply_update(cur, drawn.request)

    assert {e.field for e in errs} == set(drawn.errors)
    assert all(e.message and e.code for e in errs)
    assert drawn.request == snapshot
    # 已存配置保持不变（返回值与原对象一致，原对象也未被改动）
    assert result == cur
    assert result.to_storage_dict() == before
    assert cur.to_storage_dict() == before
    assert result.deepseek.api_key == key_before == cur.deepseek.api_key


@st.composite
def chunk_merge_cases(draw: Any) -> tuple[Settings, dict[str, Any], tuple[Any, Any, Any]]:
    """已存切分配置合法；请求只提交三元组的任意子集，按"合并后整体校验"计算预期。"""
    cur_t = draw(valid_chunk_triples())
    cur = _accepted(BASE, {"chunking": dict(cur_t)})
    req: dict[str, Any] = {}
    if draw(st.booleans()):
        req["parent_max"] = draw(plain_parent())
    if draw(st.booleans()):
        req["child_max"] = draw(plain_child())
    p = req.get("parent_max", cur_t["parent_max"])
    c = req.get("child_max", cur_t["child_max"])
    c_ok = is_int(c) and CH_CHILD[0] <= c <= CH_CHILD[1]
    if "overlap" not in req and not c_ok:
        req["overlap"] = 0  # child 不合法时必须显式给出 overlap，避免"沿用旧值是否超限"的歧义
    elif draw(st.booleans()) or not c_ok:
        req["overlap"] = draw(plain_overlap(c))
    o = req.get("overlap", cur_t["overlap"])
    return cur, req, (p, c, o)


# Feature: knowledge-agent-app, Property 1: 设置校验与存取往返
@PBT_SETTINGS
@given(case=chunk_merge_cases())
def test_chunking_partial_update_is_validated_against_stored_values(
    case: tuple[Settings, dict[str, Any], tuple[Any, Any, Any]],
) -> None:
    """部分提交的切分配置与已存值合并后整体校验：child < parent、重叠 ≤ child 的 50%。"""
    cur, req, (p, c, o) = case
    before = copy.deepcopy(cur.to_storage_dict())

    result, errs = apply_update(cur, {"chunking": copy.deepcopy(req)})

    expected = chunk_errors(p, c, o)
    assert {e.field for e in errs} == expected
    if expected:
        assert result == cur
        assert result.to_storage_dict() == before
    else:
        assert (result.chunking.parent_max, result.chunking.child_max, result.chunking.overlap) == (p, c, o)
        rest = copy.deepcopy(result.to_storage_dict())
        rest["chunking"] = before["chunking"]
        assert rest == before  # 其余分区保持不变


# --------------------------------------------------------------------------- 边界表（确定性）


def _site(host: str, **kw: Any) -> dict[str, Any]:
    return {"initial_build": {"sites": {host: kw}}}


def _p(host: str, name: str) -> str:
    return f"initial_build.sites[{host}].{name}"


def _chunk(p: Any, c: Any, o: Any) -> dict[str, Any]:
    return {"chunking": {"parent_max": p, "child_max": c, "overlap": o}}


_VUE, _LC = "cn.vuejs.org", "docs.langchain.com"

BOUNDARY_ROWS: list[tuple[dict[str, Any], tuple[str, ...]]] = [
    # DeepSeek 字段长度（需求 2.4）
    ({"deepseek": {"api_key": "k"}}, ()),
    ({"deepseek": {"api_key": "k" * 256}}, ()),
    ({"deepseek": {"api_key": " " + "k" * 256 + " "}}, ()),
    ({"deepseek": {"api_key": "k" * 257}}, ("deepseek.api_key",)),
    ({"deepseek": {"api_key": ""}}, ("deepseek.api_key",)),
    ({"deepseek": {"api_key": "   "}}, ("deepseek.api_key",)),
    ({"deepseek": {"model": "m" * 128}}, ()),
    ({"deepseek": {"model": "m" * 129}}, ("deepseek.model",)),
    ({"deepseek": {"model": " "}}, ("deepseek.model",)),
    # URL 协议与长度
    ({"deepseek": {"base_url": "http://localhost:8080"}}, ()),
    ({"deepseek": {"base_url": "HTTPS://API.DeepSeek.com/v1"}}, ()),
    ({"deepseek": {"base_url": _url_of_len(2048)}}, ()),
    ({"deepseek": {"base_url": _url_of_len(2049)}}, ("deepseek.base_url",)),
    ({"deepseek": {"base_url": "ftp://example.com"}}, ("deepseek.base_url",)),
    ({"deepseek": {"base_url": "example.com"}}, ("deepseek.base_url",)),
    ({"deepseek": {"base_url": "https://"}}, ("deepseek.base_url",)),
    ({"deepseek": {"base_url": ""}}, ("deepseek.base_url",)),
    # 切分三元组（需求 7.5）
    (_chunk(500, 100, 0), ()),
    (_chunk(8000, 2000, 1000), ()),
    (_chunk(501, 500, 250), ()),
    (_chunk(1500, 300, 150), ()),
    (_chunk(499, 100, 0), ("chunking.parent_max",)),
    (_chunk(8001, 300, 0), ("chunking.parent_max",)),
    (_chunk(1500, 99, 0), ("chunking.child_max",)),
    (_chunk(1500, 2001, 0), ("chunking.child_max",)),
    (_chunk(500, 500, 0), ("chunking.child_max",)),
    (_chunk(600, 700, 0), ("chunking.child_max",)),
    (_chunk(1500, 300, 151), ("chunking.overlap",)),
    (_chunk(1500, 300, -1), ("chunking.overlap",)),
    (_chunk(500, 500, 251), ("chunking.child_max", "chunking.overlap")),
    (_chunk(499, 99, 0), ("chunking.parent_max", "chunking.child_max")),
    # N / K / 阈值（需求 9.8、10.3）
    ({"retrieval": {"top_n": 1}}, ()),
    ({"retrieval": {"top_n": 100}}, ()),
    ({"retrieval": {"top_n": 0}}, ("retrieval.top_n",)),
    ({"retrieval": {"top_n": 101}}, ("retrieval.top_n",)),
    ({"retrieval": {"top_n": 20.0}}, ("retrieval.top_n",)),
    ({"retrieval": {"top_n": True}}, ("retrieval.top_n",)),
    ({"retrieval": {"top_k": 1}}, ()),
    ({"retrieval": {"top_k": 20}}, ()),
    ({"retrieval": {"top_k": 0}}, ("retrieval.top_k",)),
    ({"retrieval": {"top_k": 21}}, ("retrieval.top_k",)),
    ({"retrieval": {"rerank_threshold": None}}, ()),
    ({"retrieval": {"rerank_threshold": 0.0}}, ()),
    ({"retrieval": {"rerank_threshold": 1.0}}, ()),
    ({"retrieval": {"rerank_threshold": -0.01}}, ("retrieval.rerank_threshold",)),
    ({"retrieval": {"rerank_threshold": 1.01}}, ("retrieval.rerank_threshold",)),
    ({"retrieval": {"rerank_threshold": "0.5"}}, ("retrieval.rerank_threshold",)),
    # 首次构建站点配置（需求 12.3）
    ({**_site(_LC, max_pages=200)}, ()),
    ({**_site(_LC, max_pages=201)}, (_p(_LC, "max_pages"),)),
    ({**_site(_VUE, max_pages=5000)}, ()),
    ({**_site(_VUE, max_pages=5001)}, (_p(_VUE, "max_pages"),)),
    ({**_site(_VUE, max_pages=0)}, (_p(_VUE, "max_pages"),)),
    ({**_site(_VUE, max_depth=0)}, ()),
    ({**_site(_VUE, max_depth=10)}, ()),
    ({**_site(_VUE, max_depth=-1)}, (_p(_VUE, "max_depth"),)),
    ({**_site(_VUE, max_depth=11)}, (_p(_VUE, "max_depth"),)),
    ({**_site(_VUE, path_keywords=["k"] * 20)}, ()),
    ({**_site(_VUE, path_keywords=["k"] * 21)}, (_p(_VUE, "path_keywords"),)),
    ({**_site(_VUE, path_keywords=["k" * 64])}, ()),
    ({**_site(_VUE, path_keywords=["ok", "k" * 65])}, (_p(_VUE, "path_keywords") + "[1]",)),
    ({**_site(_VUE, path_keywords=["ok", " "])}, (_p(_VUE, "path_keywords") + "[1]",)),
    ({**_site(_VUE, path_prefix="/")}, ()),
    ({**_site(_VUE, path_prefix="/" + "a" * 2047)}, ()),
    ({**_site(_VUE, path_prefix="/" + "a" * 2048)}, (_p(_VUE, "path_prefix"),)),
    ({**_site(_VUE, path_prefix="docs")}, (_p(_VUE, "path_prefix"),)),
    ({**_site(_VUE, path_prefix="")}, (_p(_VUE, "path_prefix"),)),
    ({"initial_build": {"sites": {"unknown.example": {}}}}, ("initial_build.sites[unknown.example]",)),
    # 相似度阈值（需求 22.10 / 22.11）
    ({"cleaning": {"similarity_threshold": 0.5}}, ()),
    ({"cleaning": {"similarity_threshold": 1.0}}, ()),
    ({"cleaning": {"similarity_threshold": 1}}, ()),
    ({"cleaning": {"similarity_threshold": 0.9}}, ()),
    ({"cleaning": {"similarity_threshold": 0.57}}, ()),
    ({"cleaning": {"similarity_threshold": Decimal("0.50")}}, ()),
    ({"cleaning": {"similarity_threshold": 0.49}}, ("cleaning.similarity_threshold",)),
    ({"cleaning": {"similarity_threshold": 1.01}}, ("cleaning.similarity_threshold",)),
    ({"cleaning": {"similarity_threshold": 0.905}}, ("cleaning.similarity_threshold",)),
    ({"cleaning": {"similarity_threshold": 0.999}}, ("cleaning.similarity_threshold",)),
    ({"cleaning": {"similarity_threshold": "0.9"}}, ("cleaning.similarity_threshold",)),
    ({"cleaning": {"similarity_threshold": float("nan")}}, ("cleaning.similarity_threshold",)),
    # 噪声短语 / 跟踪参数上限（需求 22.11）
    ({"cleaning": {"noise_phrases": ["n"] * 200}}, ()),
    ({"cleaning": {"noise_phrases": ["n"] * 201}}, ("cleaning.noise_phrases",)),
    ({"cleaning": {"noise_phrases": ["n" * 100]}}, ()),
    ({"cleaning": {"noise_phrases": ["n" * 101]}}, ("cleaning.noise_phrases[0]",)),
    ({"cleaning": {"noise_phrases": ["a", "  "]}}, ("cleaning.noise_phrases[1]",)),
    ({"cleaning": {"tracking_params": ["t"] * 100}}, ()),
    ({"cleaning": {"tracking_params": ["t"] * 101}}, ("cleaning.tracking_params",)),
    ({"cleaning": {"tracking_params": ["t" * 64]}}, ()),
    ({"cleaning": {"tracking_params": ["t" * 65]}}, ("cleaning.tracking_params[0]",)),
    ({"cleaning": {"tracking_params": [""]}}, ("cleaning.tracking_params[0]",)),
    (
        {"cleaning": {"noise_phrases": ["n"] * 201, "tracking_params": ["t"] * 101,
                      "similarity_threshold": 0.3}},
        ("cleaning.noise_phrases", "cleaning.tracking_params", "cleaning.similarity_threshold"),
    ),
    # 调度时间（需求 13.2）
    ({"schedule": {"time": "00:00"}}, ()),
    ({"schedule": {"time": "23:59"}}, ()),
    ({"schedule": {"time": "24:00"}}, ("schedule.time",)),
    ({"schedule": {"time": "23:60"}}, ("schedule.time",)),
    ({"schedule": {"time": "9:00"}}, ("schedule.time",)),
    ({"schedule": {"time": ""}}, ("schedule.time",)),
    # 未知字段不被静默吞掉
    ({"nonsense": 1}, ("nonsense",)),
    ({"deepseek": {"apikey": "x"}}, ("deepseek.apikey",)),
]


# Feature: knowledge-agent-app, Property 1: 设置校验与存取往返
@pytest.mark.parametrize(("request_dict", "expected"), BOUNDARY_ROWS)
def test_boundary_table(request_dict: dict[str, Any], expected: tuple[str, ...]) -> None:
    """各取值范围边界：恰在边界内接受，越界一格即拒绝并指明字段。"""
    before = copy.deepcopy(BASE.to_storage_dict())
    result, errs = apply_update(BASE, request_dict)
    assert {e.field for e in errs} == set(expected)
    if expected:
        assert result == BASE
        assert result.to_storage_dict() == before
    else:
        wire = json.loads(json.dumps(result.to_storage_dict()))
        assert Settings.from_storage_dict(wire, api_key=result.deepseek.api_key) == result


# Feature: knowledge-agent-app, Property 1: 设置校验与存取往返
def test_missing_api_key_is_reported_and_non_object_requests_rejected() -> None:
    """未配置 API Key 时缺省请求报 required；非对象的请求 / 分区被拒绝。"""
    fresh = Settings()
    result, errs = apply_update(fresh, {})
    assert [e.field for e in errs] == ["deepseek.api_key"]
    assert result == fresh

    for bad in (None, [], "x", 5):
        result, errs = apply_update(BASE, bad)  # type: ignore[arg-type]
        assert errs and result == BASE

    for section in SECTIONS:
        result, errs = apply_update(BASE, {section: 5})
        assert {e.field for e in errs} == {section}
        assert result == BASE
