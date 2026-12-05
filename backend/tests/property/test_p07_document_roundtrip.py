"""属性 7：Document 往返与打印确定性。

对任意合法 Document，``parse_markdown(print_markdown(doc))`` 与 ``doc`` 等价，
并且对同一 Document 连续两次 ``print_markdown`` 得到逐字符相同的文本。

**Validates: Requirements 6.6, 6.7**
"""

from __future__ import annotations

from hypothesis import given, settings

from app.content.document import (
    Document,
    doc_diff,
    validate_document,
)
from app.content.md_parser import parse_markdown
from app.content.printer import print_markdown
from tests.strategies.documents import documents

_SETTINGS = settings(max_examples=200, deadline=None)


def _assert_roundtrip(doc: Document) -> None:
    assert validate_document(doc) == []
    text = print_markdown(doc)
    reparsed = parse_markdown(text)
    diff = doc_diff(doc, reparsed)
    assert diff is None, f"{diff}\n--- markdown ---\n{text}"


@_SETTINGS
@given(doc=documents())
def test_roundtrip_equivalent(doc: Document) -> None:
    _assert_roundtrip(doc)


@_SETTINGS
@given(doc=documents(stress_escapes=True, with_meta=False))
def test_roundtrip_equivalent_with_escape_stress(doc: Document) -> None:
    _assert_roundtrip(doc)


@_SETTINGS
@given(doc=documents(stress_escapes=True))
def test_print_is_deterministic(doc: Document) -> None:
    first = print_markdown(doc)
    second = print_markdown(doc)
    assert first == second


@_SETTINGS
@given(doc=documents(stress_escapes=True, with_meta=False))
def test_print_is_stable_after_roundtrip(doc: Document) -> None:
    """打印→解析→打印得到相同文本：打印输出是规范形式。"""
    text = print_markdown(doc)
    assert print_markdown(parse_markdown(text)) == text


def test_empty_document_roundtrip() -> None:
    doc = Document(blocks=())
    assert print_markdown(doc) == ""
    assert doc_diff(doc, parse_markdown(print_markdown(doc))) is None
