"""Property 8：非 UTF-8 编码解码（需求 6.4）。

*For any* 可用 GBK、Big5、Shift_JIS 之一编码的正文文本，将其放入声明了对应字符集的 HTML 并编码为字节后，
``parse_html`` 得到的文本与原文本一致，且输出中不出现 U+FFFD。

预言：原文本由生成器直接给出（标题 + 若干段落），HTML 由字符串拼接而成，字节由 Python 标准库
``str.encode`` 产生；期望值就是原文本本身，不复用被测代码的任何解码逻辑。字符集声明分别覆盖
``<meta charset>``、``<meta http-equiv>`` 与 HTTP ``Content-Type`` 头三种方式。

**Validates: Requirements 6.4**
"""

from __future__ import annotations

from dataclasses import dataclass, field

from hypothesis import given, settings
from hypothesis import strategies as st

from app.content.document import CodeBlock, Document, Heading, ListBlock, Paragraph, Table
from app.content.parser import parse_html

_REPLACEMENT = "\ufffd"

# 各字符集下可表示的字符范围：CJK 统一表意文字、平假名 / 片假名、全角标点、全角形式
_RANGES = (
    (0x3001, 0x303F),
    (0x3041, 0x30FF),
    (0x4E00, 0x9FFF),
    (0xFF01, 0xFF5D),
)
_ASCII = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def _alphabet(codec: str, browser_codec: str) -> list[str]:
    """可被 ``codec`` 严格编码、且编码后无歧义的非空白字符。

    无歧义 = 按浏览器（WHATWG Encoding Standard）对该标签采用的超集编码解码，仍得到同一字符。
    例如 Python 的 ``shift_jis`` 把 U+301C（波浪线）编为 0x8160，而浏览器按 windows-31j
    把 0x8160 解为 U+FF5E，二者对"同一字节"本就有分歧，不属于解码缺陷，故排除这类字符。
    """
    out: list[str] = []
    for lo, hi in _RANGES:
        for cp in range(lo, hi + 1):
            ch = chr(cp)
            if ch.isspace():
                continue
            try:
                ch.encode(codec)
            except UnicodeEncodeError:
                continue
            if ch.encode(codec).decode(browser_codec, errors="replace") != ch:
                continue
            out.append(ch)
    return out


@dataclass(frozen=True)
class _Codec:
    py_name: str  # 用于 str.encode 的 Python 编解码器
    label: str  # HTML / HTTP 头中声明的字符集标签
    alphabet: tuple[str, ...] = field(repr=False)


def _make(py_name: str, label: str, browser_codec: str) -> _Codec:
    # 字母表 = 该字符集可编码的 CJK / 假名 / 全角字符 + ASCII 字母数字
    return _Codec(py_name, label, tuple(_alphabet(py_name, browser_codec)) + tuple(_ASCII))


_CODECS = (
    _make("gbk", "gbk", "gb18030"),
    _make("gbk", "GB2312", "gb18030"),
    _make("big5", "big5", "big5hkscs"),
    _make("shift_jis", "Shift_JIS", "cp932"),
)

_DECLARE_MODES = ("meta_charset", "meta_http_equiv", "http_header")


@st.composite
def _case(draw):
    codec: _Codec = draw(st.sampled_from(_CODECS))
    text = st.text(st.sampled_from(codec.alphabet), min_size=1, max_size=60)
    heading = draw(text)
    # 每段至少 70 个字符、至少 3 段：去空白后总数 >= 200，满足 MIN_BODY_CHARS
    paragraphs = draw(
        st.lists(
            st.text(st.sampled_from(codec.alphabet), min_size=70, max_size=110),
            min_size=3,
            max_size=5,
        )
    )
    mode = draw(st.sampled_from(_DECLARE_MODES))
    return codec, heading, paragraphs, mode


def _build(codec: _Codec, heading: str, paragraphs: list[str], mode: str) -> tuple[bytes, dict[str, str]]:
    head_decl = ""
    headers: dict[str, str] = {}
    if mode == "meta_charset":
        head_decl = f'<meta charset="{codec.label}">'
    elif mode == "meta_http_equiv":
        head_decl = f'<meta http-equiv="Content-Type" content="text/html; charset={codec.label}">'
    else:
        headers = {"Content-Type": f"text/html; charset={codec.label}"}
    body = "".join(f"<p>{p}</p>" for p in paragraphs)
    html = (
        f"<!DOCTYPE html><html><head>{head_decl}<title>{heading}</title></head>"
        f"<body><article><h1>{heading}</h1>{body}</article></body></html>"
    )
    return html.encode(codec.py_name), headers


def _all_texts(doc: Document) -> list[str]:
    """文档中的全部文本片段（含元数据）。"""
    out: list[str] = []

    def walk_list(lb: ListBlock) -> None:
        for it in lb.items:
            out.append(it.text)
            if it.children:
                walk_list(it.children)

    for b in doc.blocks:
        if isinstance(b, (Heading, Paragraph)):
            out.append(b.text)
        elif isinstance(b, ListBlock):
            walk_list(b)
        elif isinstance(b, Table):
            out.extend(b.header)
            out.extend(c for r in b.rows for c in r)
        elif isinstance(b, CodeBlock):
            out.append(b.code)
    out.extend(v for v in (doc.meta.title, doc.meta.author, doc.meta.source_site) if v)
    return out


@settings(max_examples=100, deadline=None)
@given(_case())
def test_non_utf8_page_decodes_to_original_text(case) -> None:
    codec, heading, paragraphs, mode = case
    raw, headers = _build(codec, heading, paragraphs, mode)
    doc = parse_html(raw, headers, "https://example.com/page")

    # 文本与原文本一致（顺序：标题、各段落）
    expected = [heading, *paragraphs]
    actual = [b.text for b in doc.blocks if isinstance(b, (Heading, Paragraph))]
    assert len(doc.blocks) == len(expected)
    assert actual == expected

    # 全部输出文本不含 U+FFFD
    assert all(_REPLACEMENT not in t for t in _all_texts(doc))
    # <title> 与正文同源，元数据标题同样应还原
    assert doc.meta.title == heading
