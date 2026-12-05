"""属性 13：检索查询列表组装（任务 8.2）。
**Validates: Requirements 8.2, 8.3, 8.6**
被测对象：``app.retrieval.query_assembly.assemble_queries``。
预期结果由本文件内独立编写的预言函数给出，不复用被测代码的常量或判定逻辑。
"""
from __future__ import annotations

from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from app.retrieval.query_assembly import assemble_queries

# --------------------------------------------------------------------------- 独立预言

_LIMIT_LEN = 200
_LIMIT_COUNT = 2


def _is_blank(text: str) -> bool:
    return all(ch.isspace() for ch in text)


def _oracle(original: str, rewrites: Any) -> list[str]:
    """独立实现：返回期望的查询文本列表（第 1 条为原始问题）。"""
    expected = [original]
    if rewrites is None:
        return expected
    kept: list[str] = []
    for item in list(rewrites):
        if len(kept) == _LIMIT_COUNT:
            break
        if not isinstance(item, str):
            continue
        if _is_blank(item) or len(item) > _LIMIT_LEN:
            continue
        if item == original or item in kept:
            continue
        kept.append(item)
    return expected + kept


# --------------------------------------------------------------------------- 生成策略

_ALPHABET = st.sampled_from(list("abcAB 中文问题\t\n\u3000\u00a0?，"))
_short_text = st.text(alphabet=_ALPHABET, min_size=0, max_size=8)
# 长度恰在 200 边界附近及远超 200 的文本
_boundary_text = st.integers(min_value=198, max_value=203).map(lambda n: "x" * n)
_long_text = st.integers(min_value=204, max_value=600).map(lambda n: "长" * n)
_blank_text = st.text(alphabet=st.sampled_from(list(" \t\n\r\u3000\u00a0")), min_size=0, max_size=6)
_free_text = st.text(max_size=30)

_any_text = st.one_of(_short_text, _boundary_text, _long_text, _blank_text, _free_text)

# 原始问题：允许空串、超长、含空白
_original = st.one_of(_any_text, st.just(""), st.just("  前后空白 \n"))


@st.composite
def _rewrites_input(draw: st.DrawFn) -> Any:
    original = draw(_original)
    # 含与原始问题相同的项、列表内重复项、非字符串项
    item = st.one_of(
        _any_text,
        st.just(original),
        st.sampled_from(["改写A", "改写B", "改写C", "改写A"]),
        st.one_of(st.none(), st.integers()),
    )
    kind = draw(st.sampled_from(["none", "list", "tuple", "generator"]))
    if kind == "none":
        return original, None
    items = draw(st.lists(item, max_size=8))
    if kind == "list":
        return original, items
    if kind == "tuple":
        return original, tuple(items)
    return original, (x for x in items)


# --------------------------------------------------------------------------- 属性


# Feature: knowledge-agent-app, Property 13: 检索查询列表组装
@settings(max_examples=300, deadline=None)
@given(data=_rewrites_input())
def test_p13_query_assembly(data: tuple[str, Any]) -> None:
    original, rewrites = data
    # 生成器只能消费一次，先物化后分别喂给被测函数与预言
    if rewrites is not None and not isinstance(rewrites, (list, tuple)):
        rewrites = list(rewrites)
    snapshot = None if rewrites is None else list(rewrites)

    result = assemble_queries(original, rewrites)  # 任意输入均不得抛异常

    # 第 1 条：未经修改的原始问题，kind 为 original
    assert result[0].text == original
    assert result[0].kind == "original"

    # 总条数 1–3，改写数 ≤2
    assert 1 <= len(result) <= 3
    tail = result[1:]
    assert len(tail) <= 2
    assert all(q.kind == "rewrite" for q in tail)

    # 任意两条文本互不相同（含与原始问题）
    texts = [q.text for q in result]
    assert len(set(texts)) == len(texts)

    # 除第 1 条外：长度 ≤200、非空白、与原始问题不同
    for q in tail:
        assert len(q.text) <= 200
        assert q.text.strip() != ""
        assert not _is_blank(q.text)
        assert q.text != original

    # 与预言一致：保留的是满足条件的前两条，保持输入顺序，文本原样
    assert texts == _oracle(original, snapshot)

    # 输入为 None / 空 / 全部无效时仅含原始问题
    if not _oracle(original, snapshot)[1:]:
        assert len(result) == 1


# Feature: knowledge-agent-app, Property 13: 检索查询列表组装
@settings(max_examples=100, deadline=None)
@given(original=_original, rewrites=st.sampled_from([None, [], ()]))
def test_p13_none_or_empty_rewrites_only_original(original: str, rewrites: Any) -> None:
    result = assemble_queries(original, rewrites)
    assert [(q.text, q.kind) for q in result] == [(original, "original")]


# Feature: knowledge-agent-app, Property 13: 检索查询列表组装
@settings(max_examples=100, deadline=None)
@given(
    original=_original,
    invalid=st.lists(st.one_of(_blank_text, _long_text, st.none()), max_size=6),
)
def test_p13_all_invalid_rewrites_only_original(original: str, invalid: list[Any]) -> None:
    invalid = [x for x in invalid if not (isinstance(x, str) and x == original)] + [original]
    result = assemble_queries(original, invalid)
    assert [(q.text, q.kind) for q in result] == [(original, "original")]


# Feature: knowledge-agent-app, Property 13: 检索查询列表组装
@settings(max_examples=100, deadline=None)
@given(
    original=_original,
    valid=st.lists(st.text(alphabet="abc中", min_size=1, max_size=10), min_size=3, max_size=8, unique=True),
)
def test_p13_keeps_first_two_valid_in_order(original: str, valid: list[str]) -> None:
    valid = [v for v in valid if v != original]
    if len(valid) < 3:
        return
    # 在有效项之间穿插无效项与重复项，前两条有效项仍应按输入顺序保留
    noisy = ["  ", valid[0], "x" * 201, valid[0], valid[1], original, valid[2]]
    result = assemble_queries(original, noisy)
    assert [q.text for q in result] == [original, valid[0], valid[1]]
