"""retrieval/tokens.py 单元测试：标识符提取、tsvector 字面量与 tsquery 构建（需求 9.2）。"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from app.retrieval.tokens import (
    build_doc_tsv_parts,
    build_query_tsquery,
    build_tsquery,
    build_tsvector_literal,
    extract_identifiers,
    merge_query_terms,
    quote_lexeme,
    split_identifiers,
    strip_identifiers,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("使用 v-model 绑定", ["v-model"]),
        ("使用v-model指令", ["v-model"]),  # 中文紧邻标识符
        ("see a.b.c here", ["a.b.c"]),
        ("call use_state now", ["use_state"]),
        ("MAX_RETRY_COUNT=3", ["max_retry_count"]),
        ("my-component and V-Model", ["my-component", "v-model"]),
        ("a-b.c_d", ["a-b.c_d"]),  # 混合分隔符
        ("v-model v-model", ["v-model", "v-model"]),  # 每次出现各保留一项
        ("句末是 foo.bar.", ["foo.bar"]),  # 末尾标点不属于标识符
    ],
)
def test_extract_identifiers(text: str, expected: list[str]) -> None:
    assert extract_identifiers(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "defineProps ipcRenderer",  # 驼峰无分隔符，交给 jieba
        "a.b",  # 总长不足 4
        "x-y",
        "3.12 1.0.0",  # 数字开头
        "-foo __init__ _private",  # 前导分隔符不在覆盖范围
        "纯中文文本",
        "",
    ],
)
def test_extract_identifiers_ignores(text: str) -> None:
    assert extract_identifiers(text) == []


def test_split_replaces_with_single_space() -> None:
    split = split_identifiers("a中v-model指令b")
    assert split.identifiers == ["v-model"]
    assert split.residual == "a中 指令b"
    # 相邻文本不会被拼接
    assert strip_identifiers("foo v-model bar") == "foo   bar"
    assert strip_identifiers("x.y.zA") == " "  # 整个匹配被替换


def test_short_match_is_kept_in_residual() -> None:
    split = split_identifiers("a.b 与 a.b.c")
    assert split.identifiers == ["a.b.c"]
    assert split.residual == "a.b 与  "


def test_tsvector_literal_positions_and_escape() -> None:
    assert build_tsvector_literal(["v-model", "a.b.c", "v-model"]) == "'v-model':1,3 'a.b.c':2"
    assert build_tsvector_literal([]) == ""
    assert quote_lexeme("it's\\x") == "'it''s\\\\x'"
    assert build_tsvector_literal(["it's"]) == "'it''s':1"


def test_doc_tsv_parts() -> None:
    residual, literal = build_doc_tsv_parts("组件用 v-model，状态用 use_state。")
    assert "v-model" not in residual and "use_state" not in residual
    assert literal == "'v-model':1 'use_state':2"
    assert build_doc_tsv_parts("没有标识符") == ("没有标识符", "")


def test_tsquery_building() -> None:
    assert build_tsquery(["v-model", "defineprops", "组件"]) == "'v-model' | 'defineprops' | '组件'"
    assert build_tsquery(["a", "a", " ", "", "\t\n"]) == "'a'"
    assert build_tsquery(["it's", "back\\slash"]) == "'it''s' | 'back\\\\slash'"
    assert build_tsquery([]) == ""
    assert build_tsquery([" ", "\n"]) == ""


def test_merge_and_query_helper() -> None:
    assert merge_query_terms(["v-model"], ["组件", "v-model", " "]) == ["v-model", "组件"]
    identifiers = extract_identifiers("如何使用 V-Model 与 defineProps")
    terms, query = build_query_tsquery(identifiers, ["defineprops"])
    assert terms == ["v-model", "defineprops"]
    assert query == "'v-model' | 'defineprops'"
    assert build_query_tsquery([], []) == ([], "")


def test_oversized_and_nul_terms_dropped() -> None:
    assert build_tsquery(["ok", "x" * 5000, "a\x00b"]) == "'ok'"
    long_ident = "a-" + "b" * 5000
    assert extract_identifiers(long_ident) == []


@given(st.text(max_size=200))
def test_extraction_is_deterministic_and_lowercase(text: str) -> None:
    first = extract_identifiers(text)
    assert first == extract_identifiers(text)  # 文档侧与查询侧同一函数，结果一致
    assert all(i == i.lower() and len(i) >= 4 for i in first)
