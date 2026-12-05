"""属性测试：引用抽取（设计 Property 21；需求 11.1、11.2、11.5）。

预言函数 ``_oracle_numbers`` 用逐字符扫描实现，不复用被测模块的正则。
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from app.agents.citations import Citation, extract_citations, find_citation_numbers
from app.retrieval.types import ContextParent

_ASCII_DIGITS = "0123456789"
_MAX_DIGITS = 9

# ---------------------------------------------------------------------------
# 预言函数
# ---------------------------------------------------------------------------


def _oracle_numbers(text: str) -> list[int]:
    """逐字符扫描：``[`` + 1..9 位 ASCII 数字（0 或无前导零）+ ``]``，按出现顺序返回。"""
    found: list[int] = []
    for i, ch in enumerate(text):
        if ch != "[":
            continue
        j = i + 1
        while j < len(text) and text[j] in _ASCII_DIGITS:
            j += 1
        digits = text[i + 1 : j]
        if not digits or j >= len(text) or text[j] != "]":
            continue
        if len(digits) > 1 and digits[0] == "0":
            continue
        if len(digits) > _MAX_DIGITS:
            continue
        found.append(int(digits))
    return found


def _oracle_valid(text: str, m: int) -> list[int]:
    return sorted({n for n in _oracle_numbers(text) if 1 <= n <= m})


# ---------------------------------------------------------------------------
# 策略
# ---------------------------------------------------------------------------

_titles = st.one_of(
    st.none(),
    st.just(""),
    st.sampled_from([" ", "  ", "\t", "\n", " \t\r\n", "\u3000"]),
    st.text(min_size=1, max_size=20),
)


@st.composite
def _parents(draw, min_m: int = 0, max_m: int = 12) -> list[ContextParent]:
    m = draw(st.integers(min_value=min_m, max_value=max_m))
    doc_ids = [f"doc-{k}" for k in range(3)]
    result: list[ContextParent] = []
    for n in range(1, m + 1):
        result.append(
            ContextParent(
                parent_chunk_id=f"parent-{n}",
                # 少量 document_id 使不同 Parent 常常属于同一 Document
                document_id=draw(st.sampled_from(doc_ids)),
                title=draw(_titles),
                site=draw(st.sampled_from(["site-a", "site-b", ""])),
                url=f"https://example.com/{draw(st.integers(0, 3))}/{n}",
                content=draw(st.text(max_size=30)),
                number=n,
                best_score=draw(st.floats(0, 1, allow_nan=False)),
            )
        )
    return result


_digit_str = st.text(alphabet=_ASCII_DIGITS, min_size=1, max_size=12)

# 偏向于产生边界形态的文本片段：合法/非法标记、半截标记、代码块、Markdown 链接等。
_fragments = st.one_of(
    st.integers(min_value=0, max_value=15).map(lambda n: f"[{n}]"),
    _digit_str.map(lambda d: f"[{d}]"),
    st.integers(min_value=1, max_value=15).map(lambda n: f"[0{n}]"),
    st.integers(min_value=1, max_value=15).map(lambda n: f"[-{n}]"),
    st.tuples(st.integers(1, 15), st.integers(1, 15)).map(lambda t: f"[{t[0]},{t[1]}]"),
    st.tuples(st.integers(1, 15), st.integers(1, 15)).map(lambda t: f"[{t[0]}-{t[1]}]"),
    st.integers(min_value=1, max_value=15).map(lambda n: f"[ {n} ]"),
    st.integers(min_value=1, max_value=15).map(lambda n: f"[{n}](https://example.com)"),
    st.integers(min_value=1, max_value=15).map(lambda n: f"`[{n}]`"),
    st.integers(min_value=1, max_value=15).map(lambda n: f"```\n[{n}]\n```"),
    st.integers(min_value=1, max_value=15).map(lambda n: f"[{n}"),
    st.integers(min_value=1, max_value=15).map(lambda n: f"{n}]"),
    st.just("１"),  # 全角数字
    st.just("[１]"),
    st.just("[a]"),
    st.just("[]"),
    st.sampled_from(["[", "]", "[[", "]]", "(", ")", " ", "\n", "，", "。", "引用"]),
    st.text(max_size=8),
)

_texts = st.lists(_fragments, max_size=25).map("".join)


# ---------------------------------------------------------------------------
# 属性
# ---------------------------------------------------------------------------


# Feature: knowledge-agent-app, Property 21: 引用抽取
@settings(max_examples=300, deadline=None)
@given(text=_texts, parents=_parents())
def test_p21_result_is_exactly_valid_numbers_deduped_ascending(
    text: str, parents: list[ContextParent]
) -> None:
    m = len(parents)
    result = extract_citations(text, parents)
    expected = _oracle_valid(text, m)

    assert [c.n for c in result] == expected
    # 去重且严格升序
    assert all(a < b for a, b in zip(expected, expected[1:]))
    # 无效编号不进入列表
    assert all(1 <= c.n <= m for c in result)

    # 条目字段与对应 Parent 一致
    by_number = {p.number: p for p in parents}
    for c in result:
        p = by_number[c.n]
        assert isinstance(c, Citation)
        assert c.parent_chunk_id == p.parent_chunk_id
        assert c.site == p.site
        assert c.url == p.url
        assert c.content == p.content
        if p.title is None or p.title.strip() == "":
            assert c.title == p.url
        else:
            assert c.title == p.title


# Feature: knowledge-agent-app, Property 21: 引用抽取
@settings(max_examples=200, deadline=None)
@given(
    parents=_parents(min_m=1),
    data=st.data(),
)
def test_p21_valid_markers_all_cited_and_invalid_ones_ignored(
    parents: list[ContextParent], data: st.DataObject
) -> None:
    m = len(parents)
    valid_nums = data.draw(st.lists(st.integers(1, m), max_size=15))
    invalid_markers = data.draw(
        st.lists(
            st.one_of(
                st.just("[0]"),
                st.integers(m + 1, m + 1000).map(lambda n: f"[{n}]"),
                st.integers(1, 99).map(lambda n: f"[0{n}]"),
                st.integers(1, 99).map(lambda n: f"[-{n}]"),
                st.tuples(st.integers(1, m), st.integers(1, m)).map(
                    lambda t: f"[{t[0]},{t[1]}]"
                ),
                st.text(alphabet=_ASCII_DIGITS, min_size=_MAX_DIGITS + 1, max_size=40).map(
                    lambda d: f"[1{d}]"
                ),
            ),
            max_size=15,
        )
    )
    markers = [f"[{n}]" for n in valid_nums] + invalid_markers
    shuffled = data.draw(st.permutations(markers))
    sep = data.draw(st.sampled_from(["", " ", "，", "\n"]))
    text = "答复" + sep.join(shuffled)

    result = extract_citations(text, parents)
    assert [c.n for c in result] == sorted(set(valid_nums))


# Feature: knowledge-agent-app, Property 21: 引用抽取
@settings(max_examples=150, deadline=None)
@given(text=_texts)
def test_p21_zero_parents_always_empty(text: str) -> None:
    assert extract_citations(text, []) == []


# Feature: knowledge-agent-app, Property 21: 引用抽取
@settings(max_examples=150, deadline=None)
@given(parents=_parents(min_m=2), data=st.data())
def test_p21_same_document_parents_are_separate_entries(
    parents: list[ContextParent], data: st.DataObject
) -> None:
    # 强制所有 Parent 属于同一 Document，且 URL 相同
    same_doc = [
        ContextParent(
            parent_chunk_id=p.parent_chunk_id,
            document_id="doc-same",
            title=p.title,
            site=p.site,
            url="https://example.com/same",
            content=p.content,
            number=p.number,
            best_score=p.best_score,
        )
        for p in parents
    ]
    m = len(same_doc)
    nums = data.draw(st.lists(st.integers(1, m), min_size=1, max_size=15))
    text = " ".join(f"[{n}]" for n in nums)
    result = extract_citations(text, same_doc)

    assert [c.n for c in result] == sorted(set(nums))
    assert len({c.parent_chunk_id for c in result}) == len(result)
    assert {c.url for c in result} == {"https://example.com/same"}


# Feature: knowledge-agent-app, Property 21: 引用抽取
@settings(max_examples=150, deadline=None)
@given(
    parents=_parents(min_m=1),
    title=st.one_of(st.none(), st.just(""), st.sampled_from([" ", "\t", "\n ", "\u3000"])),
    n_data=st.data(),
)
def test_p21_blank_title_falls_back_to_url(
    parents: list[ContextParent], title: str | None, n_data: st.DataObject
) -> None:
    n = n_data.draw(st.integers(1, len(parents)))
    target = parents[n - 1]
    patched = [
        ContextParent(
            parent_chunk_id=p.parent_chunk_id,
            document_id=p.document_id,
            title=title if p.number == n else p.title,
            site=p.site,
            url=p.url,
            content=p.content,
            number=p.number,
            best_score=p.best_score,
        )
        for p in parents
    ]
    result = extract_citations(f"见[{n}]", patched)
    assert len(result) == 1
    assert result[0].title == target.url
    assert result[0].url == target.url


# Feature: knowledge-agent-app, Property 21: 引用抽取
@settings(max_examples=200, deadline=None)
@given(parents=_parents(min_m=1), data=st.data())
def test_p21_truncated_reply_does_not_raise_and_ignores_partial_marker(
    parents: list[ContextParent], data: st.DataObject
) -> None:
    m = len(parents)
    n = data.draw(st.integers(1, m))
    prefix = data.draw(st.text(max_size=20).filter(lambda s: "[" not in s and "]" not in s))
    partial = data.draw(st.sampled_from(["[", f"[{n}", "[0", "[1234567890"]))

    # 半截标记不计入；前面完整的标记照常计入
    assert extract_citations(prefix + partial, parents) == []
    result = extract_citations(f"[{n}]{prefix}{partial}", parents)
    assert [c.n for c in result] == [n]

    # 任意截断位置都不抛异常，且结果与预言一致
    text = data.draw(_texts)
    cut = data.draw(st.integers(0, len(text)))
    assert [c.n for c in extract_citations(text[:cut], parents)] == _oracle_valid(
        text[:cut], m
    )


# Feature: knowledge-agent-app, Property 21: 引用抽取
@settings(max_examples=150, deadline=None)
@given(parents=_parents(min_m=3), data=st.data())
def test_p21_consecutive_markers_and_markdown_links_are_counted(
    parents: list[ContextParent], data: st.DataObject
) -> None:
    m = len(parents)
    a = data.draw(st.integers(1, m))
    b = data.draw(st.integers(1, m))
    c = data.draw(st.integers(1, m))

    assert [x.n for x in extract_citations(f"结论[{a}][{b}]", parents)] == sorted({a, b})
    assert [x.n for x in extract_citations(f"[{c}](https://example.com/x)", parents)] == [c]
    assert [x.n for x in extract_citations(f"`[{c}]`\n```\n[{a}]\n```", parents)] == sorted(
        {a, c}
    )


# Feature: knowledge-agent-app, Property 21: 引用抽取
@settings(max_examples=300, deadline=None)
@given(
    text=st.one_of(st.text(max_size=200), _texts),
    parents=_parents(),
)
def test_p21_never_raises_on_arbitrary_text(text: str, parents: list[ContextParent]) -> None:
    result = extract_citations(text, parents)
    assert isinstance(result, list)
    assert [c.n for c in result] == _oracle_valid(text, len(parents))
    # find_citation_numbers 保持出现顺序，且与预言一致
    assert find_citation_numbers(text) == _oracle_numbers(text)
