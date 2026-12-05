"""HTML → 结构化 Document（设计 5.2 ``parse_html``，需求 6.1 – 6.4）。

处理流程：

1. **解码**（:func:`decode_html`）：BOM → HTTP ``Content-Type`` 的 charset → HTML ``<meta>`` /
   XML 声明 → UTF-8 → ``charset-normalizer`` 检测；统一成 ``str``（即 UTF-8 文本）。声明为
   ``gb2312`` / ``gbk`` / ``big5`` / ``latin-1`` 等的页面按浏览器惯例使用其超集（gb18030、
   big5hkscs、cp1252）。所有手段都失败时抛出 ``ENCODING_UNKNOWN``。严格解码，因此原网页无乱码时
   输出不会出现 U+FFFD。
2. **定位正文**：站点选择器（``main_node_selectors``，CSS 选择器列表，按顺序尝试）→
   ``<article>`` → ``<main>`` → ``[role=main]`` → ``readability-lxml`` → ``<body>``（最后兜底）。
   某一阶段得到的正文不足 200 个非空白字符时继续尝试后续阶段，全部不足时采用其中最长者。
3. **DOM 走查**（``_Walker``）：按文档顺序生成 ``Heading`` / ``Paragraph`` / ``ListBlock`` /
   ``Table`` / ``CodeBlock``；跳过 ``nav, footer, aside, script, style, noscript, form,
   iframe`` 等标签，以及 class / id 中含 ``comment、advert、ad、sidebar、breadcrumb`` 等词的元素。
   每处理一个节点检查一次截止时间（默认 30 秒，时钟可注入）。
4. **元数据**：标题、作者、发布时间（``python-dateutil`` → ISO 8601）、来源 URL、来源站点。

选择器接口约定
    ``main_node_selectors`` 是 ``SourceAdapter.main_node_selectors()`` 返回的 CSS 选择器列表
    （``lxml`` / ``cssselect`` 语法）。按顺序尝试，第一个命中且含文本的选择器生效；同一选择器命中多个
    节点时取文本最长者。站点选择器命中的节点不做"噪声"自检（适配器明确指定的节点被信任），但节点内部
    的噪声仍会被剔除。非法选择器被忽略。可选的 ``author_selectors`` 同理，取命中节点的文本作为作者。

``Document`` 合法性（``validate_document``）的保证方式
    * 标题 / 列表项 / 表格单元格：行内格式展平后合并所有空白（含 ``<br>``）为单个空格并去首尾空白。
    * 段落：文本节点内的空白（含源码换行）合并为空格，仅 ``<br>`` 产生 ``\\n``；连续 ``<br>``
      （空行）把段落拆成两个段落，因此段落内部不会出现空行。
    * 代码块：``\\r``、``\\x00`` 被移除（``\\r\\n`` / ``\\r`` 统一成 ``\\n``）；缩进、空行逐字符保留；
      去掉 HTML 规定应忽略的起始换行与末尾的一个换行；语言标注为不含空白 / 反引号的非空串，否则为
      ``None``。
    * **相邻同类型顶层列表**（两个 ``<ul>`` 或两个 ``<ol>`` 紧挨着，中间没有其他块）：合并为一个
      ``ListBlock``，条目依次拼接，不丢任何文字（有序性不同的相邻列表本来就合法，保持原样）。
    * 列表项内的代码块 / 表格（``Document`` 的列表项只能容纳文本与子列表）：提升为顶层块，放在
      **所属顶层列表项之后**，并在该处把顶层列表拆成两段（其间隔着被提升的块，因此不会相邻）。
      阅读顺序在顶层列表项粒度上得以保留。
    * 列表项文本为空但有子列表：子列表条目直接并入当前列表（不丢文字）；文本与子列表都为空的条目丢弃。
    * 表格：无 ``thead`` 时首行为表头；``colspan`` 用空单元格补位，``rowspan`` 在后续行占位；
      列数统一为"表头与各行中的最大列数"，较短的行以空单元格补齐（比"截断到表头列数"不丢文字）。
      仅含 1 个单元格的表格 / Pygments ``highlighttable`` 视为布局表格，按普通容器处理。

纯文本约定：行内格式（强调、链接、行内代码）展平为文字，链接目标丢弃；图片、音视频、SVG 等
非文字内容丢弃（不使用 alt）。残留 HTML 标签、噪声短语、空白规范化与内容哈希由 Content_Cleaner
（5.11）负责，本模块不做。

公开 API：:func:`parse_html`、:func:`decode_html`、:class:`ParseError`、
:class:`ParseErrorCategory`、:func:`body_char_count`、``MIN_BODY_CHARS``、
``PARSE_TIMEOUT_SECONDS``。
"""

from __future__ import annotations

import codecs
import json
import re
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, Iterable, Iterator, Mapping, Optional, Sequence
from urllib.parse import urlsplit

import lxml.etree
import lxml.html
from charset_normalizer import from_bytes
from dateutil import parser as _dateutil_parser
from lxml.cssselect import CSSSelector

from app.content.document import (
    Block,
    CodeBlock,
    DocMeta,
    Document,
    Heading,
    ListBlock,
    ListItem,
    Paragraph,
    Table,
)

__all__ = [
    "MIN_BODY_CHARS",
    "PARSE_TIMEOUT_SECONDS",
    "ParseError",
    "ParseErrorCategory",
    "body_char_count",
    "decode_html",
    "parse_html",
]

MIN_BODY_CHARS = 200
PARSE_TIMEOUT_SECONDS = 30.0


# ---------------------------------------------------------------- 错误


class ParseErrorCategory(str, Enum):
    """解析失败类别（需求 6.3）；``value`` 为报告中展示的中文名称。"""

    NO_CONTENT = "无正文"
    TOO_SHORT = "正文过短"
    TIMEOUT = "解析超时"
    ENCODING_UNKNOWN = "编码无法识别"


class ParseError(Exception):
    """解析错误：携带网页 URL 与失败类别。"""

    def __init__(self, url: str, category: ParseErrorCategory, detail: str = "") -> None:
        self.url = url
        self.category = category
        self.detail = detail
        msg = f"解析失败 [{category.value}] {url}"
        if detail:
            msg += f"：{detail}"
        super().__init__(msg)


# ---------------------------------------------------------------- 解码

_CHARSET_HEADER_RE = re.compile(r"charset\s*=\s*[\"']?\s*([\w.:\-]+)", re.IGNORECASE)
_META_CHARSET_RE = re.compile(rb"<meta[^>]{0,400}?charset\s*=\s*[\"']?\s*([\w.:\-]+)", re.IGNORECASE)
_XML_ENCODING_RE = re.compile(rb"<\?xml[^>]{0,200}?encoding\s*=\s*[\"']([\w.\-]+)[\"']", re.IGNORECASE)
_SNIFF_BYTES = 16384

# 浏览器惯例：声明为窄编码时使用其超集
_CHARSET_ALIASES = {
    "gb2312": "gb18030",
    "gbk": "gb18030",
    "gb_2312-80": "gb18030",
    "x-gbk": "gb18030",
    "big5": "big5hkscs",
    "big5-hkscs": "big5hkscs",
    "iso-8859-1": "cp1252",
    "iso8859-1": "cp1252",
    "latin1": "cp1252",
    "latin-1": "cp1252",
    "l1": "cp1252",
    "ascii": "cp1252",
    "us-ascii": "cp1252",
    "shift_jis": "cp932",
    "shift-jis": "cp932",
    "x-sjis": "cp932",
    "euc-kr": "cp949",
}
_LATIN_FAMILY = {"cp1252"}


def _header_charset(headers: Optional[Mapping[str, str]]) -> Optional[str]:
    if not headers:
        return None
    for k, v in headers.items():
        if str(k).lower() == "content-type":
            m = _CHARSET_HEADER_RE.search(str(v))
            return m.group(1) if m else None
    return None


def _canonical_codec(label: str) -> Optional[str]:
    label = label.strip().strip("\"'").lower()
    if not label:
        return None
    label = _CHARSET_ALIASES.get(label, label)
    try:
        return codecs.lookup(label).name
    except LookupError:
        return None


def _bom_codec(raw: bytes) -> Optional[str]:
    if raw.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return "utf-32"
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    return None


def _strict_decode(raw: bytes, codec: str) -> Optional[str]:
    try:
        return raw.decode(codec)
    except (UnicodeDecodeError, LookupError):
        return None


def decode_html(raw: bytes, headers: Optional[Mapping[str, str]] = None, url: str = "") -> str:
    """把网页字节解码为文本（UTF-8 语义的 ``str``）。

    优先级：BOM → HTTP 头 charset → ``<meta charset>`` / XML 声明 → UTF-8 → charset-normalizer。
    全部失败抛出 ``ParseError(ENCODING_UNKNOWN)``。换行统一为 ``\\n``，去除 ``\\x00`` 与 BOM。
    """
    text = _decode(raw, headers, url)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return text.lstrip("\ufeff")


def _decode(raw: bytes, headers: Optional[Mapping[str, str]], url: str) -> str:
    if not raw:
        return ""
    bom = _bom_codec(raw)
    if bom:
        out = _strict_decode(raw, bom)
        if out is not None:
            return out

    declared: list[str] = []
    hdr = _header_charset(headers)
    head = raw[:_SNIFF_BYTES]
    meta_m = _META_CHARSET_RE.search(head) or _XML_ENCODING_RE.search(head)
    meta = meta_m.group(1).decode("ascii", "ignore") if meta_m else None
    hdr_codec = _canonical_codec(hdr) if hdr else None
    meta_codec = _canonical_codec(meta) if meta else None
    # 服务器常给出笼统的 ISO-8859-1 头，而页面 meta 才是真实编码：此时 meta 优先
    if hdr_codec in _LATIN_FAMILY and meta_codec and meta_codec not in _LATIN_FAMILY:
        declared = [meta_codec, hdr_codec]
    else:
        declared = [c for c in (hdr_codec, meta_codec) if c]

    ascii_only = raw.isascii()
    for codec in declared:
        if codec in _LATIN_FAMILY and not ascii_only:
            # 声明为 latin-1 但内容恰好是合法 UTF-8：几乎一定是错标的 UTF-8
            out = _strict_decode(raw, "utf-8")
            if out is not None:
                return out
        out = _strict_decode(raw, codec)
        if out is not None:
            return out

    out = _strict_decode(raw, "utf-8")
    if out is not None:
        return out

    best = from_bytes(raw).best()
    if best is not None:
        return str(best)
    raise ParseError(url, ParseErrorCategory.ENCODING_UNKNOWN, "无法识别字符编码")


# ---------------------------------------------------------------- 标签与噪声规则

_HEADING_LEVEL = {f"h{i}": i for i in range(1, 7)}

_NOISE_TAGS = frozenset(
    {
        "nav", "footer", "aside", "script", "style", "noscript", "form", "iframe", "template",
        "head", "title", "meta", "link", "base", "button", "select", "textarea", "input",
        "object", "embed", "dialog", "datalist", "option", "optgroup",
    }
)
_DROP_TAGS = frozenset({"img", "picture", "video", "audio", "source", "track", "svg", "canvas", "map", "area"})
_BLOCK_TAGS = frozenset(
    {
        "html", "body", "address", "article", "aside", "blockquote", "details", "dialog", "dd", "div",
        "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4",
        "h5", "h6", "header", "hgroup", "hr", "li", "main", "nav", "ol", "p", "pre", "section",
        "table", "ul", "summary", "center", "caption", "tr", "td", "th", "thead", "tbody", "tfoot",
        "legend", "menu", "dir",
    }
)
_BLOCK_TUPLE = tuple(_BLOCK_TAGS)
# 文本级标签：class / id 只在块级元素上判定噪声（避免把 hljs-comment 之类的语法高亮 span 误删）
_TEXT_LEVEL_TAGS = frozenset(
    {
        "span", "a", "code", "kbd", "samp", "var", "em", "strong", "b", "i", "u", "s", "mark", "small",
        "sub", "sup", "abbr", "cite", "q", "time", "font", "label", "del",
    }
)
_NOISE_ROLES = frozenset({"navigation", "complementary", "contentinfo", "search", "banner"})
_NOISE_WORDS = frozenset(
    {
        "comment", "comments", "commentlist", "respond", "disqus", "sidebar", "sidebars", "breadcrumb",
        "breadcrumbs", "navbar", "nav", "navigation", "footer", "share", "sharing", "social", "related",
        "ad", "ads", "adsbygoogle", "cookie", "cookies", "popup", "modal", "newsletter", "subscribe",
        "pagination", "pager", "linenos", "lineno",
    }
)
_NOISE_PREFIXES = ("advert", "sponsor", "recommend")
_CODE_NOISE_WORDS = frozenset({"linenos", "lineno", "copy", "clipboard", "gutter"})
_CODE_SKIP_TAGS = frozenset({"script", "style", "button", "svg", "noscript"})
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_WORD_SPLIT_RE = re.compile(r"[-_:.\s]+")
_WS_RE = re.compile(r"\s+")
_HIDDEN_STYLE_RE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.IGNORECASE)
_PERMALINK_TEXTS = frozenset({"#", "¶", "§", "🔗", "∞"})
_PERMALINK_WORDS = frozenset({"headerlink", "anchor", "permalink", "heading-link", "header-anchor", "anchorjs-link"})


def _words(value: str) -> list[str]:
    return [w for w in _WORD_SPLIT_RE.split(_CAMEL_RE.sub("-", value).lower()) if w]


def _has_noise_word(value: Optional[str]) -> bool:
    if not value:
        return False
    for tok in value.split():
        for w in _words(tok):
            if w in _NOISE_WORDS or w.startswith(_NOISE_PREFIXES):
                return True
    return False


def _has_code_noise_word(value: Optional[str]) -> bool:
    if not value:
        return False
    return any(w in _CODE_NOISE_WORDS for tok in value.split() for w in _words(tok))


def _contains_main(el) -> bool:
    return (
        next(el.iterdescendants("article", "main"), None) is not None
        or bool(el.xpath(".//*[@role='main']"))
    )


def _has_block_descendant(el) -> bool:
    return next(el.iterdescendants(*_BLOCK_TUPLE), None) is not None


def _text_len(el) -> int:
    return len("".join(el.itertext()).strip())


def _classes(el) -> list[str]:
    return (el.get("class") or "").split()


# ---------------------------------------------------------------- 代码语言

_LANG_CLASS_RE = re.compile(r"^(?:highlight-source|language|lang|highlight|prism-lang)[-_:](.+)$", re.IGNORECASE)
_LANG_DATA_ATTRS = ("data-lang", "data-language", "data-code-lang", "data-code-language")
_LANG_NONE = frozenset({"none", "default", "nohighlight", "no-highlight", "auto", "notranslate"})
_LANG_BARE_MARKERS = frozenset({"hljs", "sourcecode"})
_LANG_BARE_IGNORE = frozenset(
    {
        "hljs", "sourcecode", "numbersource", "numberlines", "highlight", "prettyprint", "prettyprinted",
        "linenums", "notranslate", "code", "codeblock", "line-numbers", "highlighter-rouge", "shiki",
    }
)


def _clean_lang(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    parts = value.replace("`", " ").strip().strip(";").split()
    if not parts:
        return None
    lang = parts[0].strip(";")
    if not lang or len(lang) > 40 or lang.lower() in _LANG_NONE:
        return None
    return lang


def _lang_of(el) -> Optional[str]:
    for attr in _LANG_DATA_ATTRS:
        lang = _clean_lang(el.get(attr))
        if lang:
            return lang
    toks = _classes(el)
    for i, tok in enumerate(toks):
        low = tok.lower()
        if low in ("brush:", "brush") and i + 1 < len(toks):
            lang = _clean_lang(toks[i + 1])
            if lang:
                return lang
        m = _LANG_CLASS_RE.match(tok)
        if m:
            lang = _clean_lang(m.group(1))
            if lang:
                return lang
    lows = {t.lower() for t in toks}
    if lows & _LANG_BARE_MARKERS:
        for tok in toks:
            if tok.lower() not in _LANG_BARE_IGNORE and not tok.lower().startswith("hljs"):
                lang = _clean_lang(tok)
                if lang:
                    return lang
    return None


def _code_lang(pre) -> Optional[str]:
    code = next((c for c in pre if isinstance(c.tag, str) and c.tag.lower() == "code"), None)
    if code is not None:
        lang = _lang_of(code)
        if lang:
            return lang
    lang = _lang_of(pre)
    if lang:
        return lang
    anc = pre.getparent()
    for _ in range(2):
        if anc is None or not isinstance(anc.tag, str) or anc.tag.lower() not in ("div", "figure", "section"):
            break
        if len(anc.xpath(".//pre")) == 1:
            lang = _lang_of(anc)
            if lang:
                return lang
        anc = anc.getparent()
    return None


# ---------------------------------------------------------------- DOM 走查器


@dataclass
class _Item:
    buf: list[str] = field(default_factory=list)
    kids: list[ListBlock] = field(default_factory=list)


def _merge_lists(a: Optional[ListBlock], b: ListBlock) -> ListBlock:
    if a is None:
        return b
    return ListBlock(a.ordered, a.items + b.items)


def _merge_adjacent_lists(blocks: list[Block]) -> list[Block]:
    """相邻同类型顶层列表合并（条目拼接）；有序性不同的相邻列表保持原样。"""
    out: list[Block] = []
    for b in blocks:
        if isinstance(b, ListBlock) and out and isinstance(out[-1], ListBlock) and out[-1].ordered == b.ordered:
            out[-1] = ListBlock(b.ordered, out[-1].items + b.items)
        else:
            out.append(b)
    return out


def _collapse(parts: Iterable[str]) -> str:
    return " ".join("".join(parts).split())


class _Walker:
    def __init__(self, clock: Callable[[], float], deadline: float, url: str) -> None:
        self._clock = clock
        self._deadline = deadline
        self._url = url

    # -- 公共 ---------------------------------------------------------

    def tick(self) -> None:
        if self._clock() > self._deadline:
            raise ParseError(self._url, ParseErrorCategory.TIMEOUT, "解析耗时超过限制")

    def blocks_of(self, node) -> list[Block]:
        out: list[Block] = []
        buf: list[str] = []
        self._container(node, out, buf)
        self._flush(buf, out)
        return _merge_adjacent_lists(out)

    # -- 噪声判定 -----------------------------------------------------

    def is_noise(self, el) -> bool:
        tag = el.tag.lower()
        if tag in _NOISE_TAGS:
            if tag == "form":
                # 部分站点（ASP.NET 等）用一个 <form> 包住整页：含正文结构时不当噪声
                return (
                    next(el.iterdescendants("pre", "table", "article", "main", *_HEADING_LEVEL), None) is None
                )
            return True
        if el.get("hidden") is not None:
            return True
        style = el.get("style")
        if style and _HIDDEN_STYLE_RE.search(style):
            return True
        role = (el.get("role") or "").strip().lower()
        if role in _NOISE_ROLES:
            return True
        if tag in _TEXT_LEVEL_TAGS:
            return False
        if (_has_noise_word(el.get("class")) or _has_noise_word(el.get("id"))) and not _contains_main(el):
            return True
        return False

    def in_noise(self, el) -> bool:
        """节点自身或任一祖先是噪声。"""
        cur = el
        while cur is not None:
            if isinstance(cur.tag, str) and cur.tag.lower() not in ("html", "body") and self.is_noise(cur):
                return True
            cur = cur.getparent()
        return False

    # -- 文本片段 -----------------------------------------------------

    @staticmethod
    def _text_piece(buf: list[str], s: Optional[str]) -> None:
        if s:
            buf.append(_WS_RE.sub(" ", s))

    def _inline_node(self, el, buf: list[str], heading: bool = False) -> None:
        self.tick()
        if not isinstance(el.tag, str):
            return
        tag = el.tag.lower()
        if tag == "br":
            buf.append("\n")
            return
        if tag in _DROP_TAGS or self.is_noise(el):
            return
        if heading and tag == "a" and self._is_permalink(el):
            return
        block = tag in _BLOCK_TAGS
        if block:
            buf.append(" ")
        self._text_piece(buf, el.text)
        for g in el:
            self._inline_node(g, buf, heading)
            self._text_piece(buf, g.tail)
        if block:
            buf.append(" ")

    @staticmethod
    def _is_permalink(a) -> bool:
        text = "".join(a.itertext()).strip()
        if text in _PERMALINK_TEXTS:
            return True
        return any(tok.lower() in _PERMALINK_WORDS for tok in _classes(a))

    def _inline_text(self, el, *, heading: bool = False) -> str:
        """元素内容展平为单行文本（合并全部空白，含 <br>）。"""
        buf: list[str] = []
        self._text_piece(buf, el.text)
        for c in el:
            self._inline_node(c, buf, heading)
            self._text_piece(buf, c.tail)
        return _collapse(buf)

    def _flush(self, buf: list[str], out: list[Block]) -> None:
        text = "".join(buf)
        buf.clear()
        if not text.strip():
            return
        group: list[str] = []
        for line in text.split("\n"):
            line = " ".join(line.split())
            if line:
                group.append(line)
            elif group:
                out.append(Paragraph("\n".join(group)))
                group = []
        if group:
            out.append(Paragraph("\n".join(group)))

    # -- 容器与块 -----------------------------------------------------

    def _container(self, el, out: list[Block], buf: list[str]) -> None:
        self._text_piece(buf, el.text)
        for child in el:
            self._node(child, out, buf)
            self._text_piece(buf, child.tail)

    def _node(self, el, out: list[Block], buf: list[str]) -> None:
        self.tick()
        if not isinstance(el.tag, str):
            return
        tag = el.tag.lower()
        if tag == "br":
            buf.append("\n")
            return
        if tag in _DROP_TAGS or self.is_noise(el):
            return
        if tag == "hr":
            self._flush(buf, out)
            return
        level = _HEADING_LEVEL.get(tag)
        if level is not None:
            self._flush(buf, out)
            text = self._inline_text(el, heading=True)
            if text:
                out.append(Heading(level, text))
            return
        if tag == "pre":
            self._flush(buf, out)
            cb = self._code_block(el)
            if cb is not None:
                out.append(cb)
            return
        if tag in ("ul", "ol"):
            self._flush(buf, out)
            lb = self._list_block(el, [], out)
            if lb is not None:
                out.append(lb)
            return
        if tag == "table":
            self._flush(buf, out)
            self._table(el, out)
            return
        if tag in _BLOCK_TAGS or _has_block_descendant(el):
            self._flush(buf, out)
            self._container(el, out, buf)
            self._flush(buf, out)
            return
        self._inline_node(el, buf)

    # -- 代码块 -------------------------------------------------------

    def _code_parts(self, el, parts: list[str]) -> None:
        self.tick()
        parts.append(el.text or "")
        for c in el:
            if isinstance(c.tag, str):
                t = c.tag.lower()
                if t == "br":
                    parts.append("\n")
                elif t in _CODE_SKIP_TAGS or _has_code_noise_word(c.get("class")) or _has_code_noise_word(c.get("id")):
                    pass
                else:
                    self._code_parts(c, parts)
                    if t in ("div", "p", "li"):
                        last = next((p for p in reversed(parts) if p), "")
                        if not last.endswith("\n") and not (c.tail or "").startswith("\n"):
                            parts.append("\n")
            parts.append(c.tail or "")

    def _code_block(self, pre) -> Optional[CodeBlock]:
        parts: list[str] = []
        self._code_parts(pre, parts)
        code = "".join(parts).replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
        if code.startswith("\n"):
            code = code[1:]
        if code.endswith("\n"):
            code = code[:-1]
        if not code.strip():
            return None
        return CodeBlock(_code_lang(pre), code)

    # -- 列表 ---------------------------------------------------------

    def _list_block(self, el, hoist: list[Block], top_out: Optional[list[Block]]) -> Optional[ListBlock]:
        """构建列表。``top_out`` 非 None 表示顶层列表：条目内被提升的块放在该顶层条目之后并拆分列表。"""
        ordered = el.tag.lower() == "ol"
        items: list[ListItem] = []

        def settle(local: list[Block]) -> None:
            nonlocal items
            if top_out is not None and local:
                if items:
                    top_out.append(ListBlock(ordered, tuple(items)))
                    items = []
                top_out.extend(local)

        stray: list[str] = []
        self._text_piece(stray, el.text)

        def take_stray() -> None:
            text = _collapse(stray)
            stray.clear()
            if text:
                items.append(ListItem(text))

        for child in el:
            self.tick()
            if isinstance(child.tag, str):
                tag = child.tag.lower()
                local: list[Block] = [] if top_out is not None else hoist
                if tag in _DROP_TAGS or self.is_noise(child):
                    pass
                elif tag == "li":
                    take_stray()
                    items.extend(self._list_item(child, local))
                elif tag in ("ul", "ol"):
                    take_stray()
                    nested = self._list_block(child, local, None)
                    if nested is not None:
                        if items:
                            last = items[-1]
                            items[-1] = ListItem(last.text, _merge_lists(last.children, nested))
                        else:
                            items.extend(nested.items)
                else:
                    # <ul> 里的非 <li> 内容：作为独立条目处理
                    take_stray()
                    it = _Item()
                    self._li_node(child, it, local)
                    items.extend(self._finish_item(it))
                if top_out is not None:
                    settle(local)
            self._text_piece(stray, child.tail)
        take_stray()
        return ListBlock(ordered, tuple(items)) if items else None

    def _list_item(self, li, hoist: list[Block]) -> list[ListItem]:
        it = _Item()
        self._text_piece(it.buf, li.text)
        for child in li:
            self._li_node(child, it, hoist)
            self._text_piece(it.buf, child.tail)
        return self._finish_item(it)

    def _li_node(self, el, it: _Item, hoist: list[Block]) -> None:
        self.tick()
        if not isinstance(el.tag, str):
            return
        tag = el.tag.lower()
        if tag == "br":
            it.buf.append(" ")
            return
        if tag in _DROP_TAGS or self.is_noise(el) or tag == "hr":
            return
        if tag in ("ul", "ol"):
            nested = self._list_block(el, hoist, None)
            if nested is not None:
                it.kids.append(nested)
            return
        if tag == "pre":
            it.buf.append(" ")
            cb = self._code_block(el)
            if cb is not None:
                hoist.append(cb)
            return
        if tag == "table":
            it.buf.append(" ")
            tmp: list[Block] = []
            self._table(el, tmp)
            hoist.extend(tmp)
            return
        if tag in _HEADING_LEVEL:
            it.buf.append(" ")
            it.buf.append(self._inline_text(el, heading=True))
            it.buf.append(" ")
            return
        if tag in _BLOCK_TAGS or _has_block_descendant(el):
            it.buf.append(" ")
            self._text_piece(it.buf, el.text)
            for g in el:
                self._li_node(g, it, hoist)
                self._text_piece(it.buf, g.tail)
            it.buf.append(" ")
            return
        self._inline_node(el, it.buf)

    @staticmethod
    def _finish_item(it: _Item) -> list[ListItem]:
        text = _collapse(it.buf)
        children: Optional[ListBlock] = None
        for k in it.kids:
            children = _merge_lists(children, k)
        if text:
            return [ListItem(text, children)]
        if children is not None:
            return list(children.items)  # 无文本的条目：子条目并入当前列表，不丢文字
        return []

    # -- 表格 ---------------------------------------------------------

    def _table(self, el, out: list[Block]) -> None:
        rows_src: list[tuple[object, bool]] = []  # (tr, 是否位于 thead)
        for child in el:
            if not isinstance(child.tag, str):
                continue
            t = child.tag.lower()
            if t == "tr":
                rows_src.append((child, False))
            elif t in ("thead", "tbody", "tfoot"):
                for tr in child:
                    if isinstance(tr.tag, str) and tr.tag.lower() == "tr":
                        rows_src.append((tr, t == "thead"))
            elif t == "caption":
                cap = self._inline_text(child)
                if cap:
                    out.append(Paragraph(cap))
        if not rows_src:
            return
        cells_per_row = [
            [c for c in tr if isinstance(c.tag, str) and c.tag.lower() in ("td", "th")] for tr, _ in rows_src
        ]
        total_cells = sum(len(c) for c in cells_per_row)
        if total_cells == 0:
            return
        if total_cells == 1 or any("highlighttable" in c.lower() for c in _classes(el)):
            # 布局表格：按普通容器处理其中的单元格
            buf: list[str] = []
            for cells in cells_per_row:
                for c in cells:
                    self.tick()
                    if not self.is_noise(c):
                        self._container(c, out, buf)
                        self._flush(buf, out)
            return

        grid: list[list[str]] = []
        occupied: dict[int, int] = {}
        for cells in cells_per_row:
            row: list[str] = []
            col = 0

            def fill_occupied() -> None:
                nonlocal col
                while occupied.get(col, 0) > 0:
                    row.append("")
                    occupied[col] -= 1
                    col += 1

            for cell in cells:
                self.tick()
                fill_occupied()
                text = self._inline_text(cell)
                colspan = min(_int_attr(cell, "colspan"), 100)
                rowspan = min(_int_attr(cell, "rowspan"), 1000)
                start = col
                row.append(text)
                col += 1
                for _ in range(colspan - 1):
                    row.append("")
                    col += 1
                if rowspan > 1:
                    for c in range(start, start + colspan):
                        occupied[c] = rowspan - 1
            fill_occupied()
            grid.append(row)

        header_idx = next((i for i, (_, in_head) in enumerate(rows_src) if in_head), 0)
        header = grid[header_idx]
        data = [r for i, r in enumerate(grid) if i != header_idx and any(c for c in r)]
        if not any(header) and not data:
            return
        width = max([len(header)] + [len(r) for r in data])
        header_t = tuple(header + [""] * (width - len(header)))
        rows_t = tuple(tuple(r + [""] * (width - len(r))) for r in data)
        out.append(Table(header_t, rows_t))


def _int_attr(el, name: str) -> int:
    try:
        return max(1, int((el.get(name) or "1").strip()))
    except ValueError:
        return 1


# ---------------------------------------------------------------- 元数据

_AUTHOR_META_KEYS = (
    "author", "article:author", "dc.creator", "dcterms.creator", "parsely-author", "sailthru.author", "byl",
)
_DATE_META_KEYS = (
    "article:published_time", "og:published_time", "datepublished", "publishdate", "publish_date", "pubdate",
    "date", "dc.date.issued", "dc.date", "dcterms.created", "sailthru.date", "parsely-pub-date",
    "article:published",
)
_CN_DATE_RE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]?")
_AUTHOR_PREFIX_RE = re.compile(r"^\s*(?:by|作者|文|撰文)\s*[:：]?\s+|^\s*(?:作者|撰文)\s*[:：]\s*", re.IGNORECASE)
_DEF1 = datetime(2000, 1, 1)
_DEF2 = datetime(2001, 2, 2)


def _to_iso(value: Optional[str]) -> Optional[str]:
    """尽力解析为 ISO 8601；缺年 / 月 / 日或无法解析返回 None。"""
    if not value:
        return None
    s = value.strip()
    if not s or len(s) > 100 or not any(ch.isdigit() for ch in s):
        return None
    if s.isdigit() and len(s) in (10, 13):
        ts = int(s) / (1000 if len(s) == 13 else 1)
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            return None
    s = _CN_DATE_RE.sub(r"\1-\2-\3 ", s)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = _dateutil_parser.parse(s, default=_DEF1)
            b = _dateutil_parser.parse(s, default=_DEF2)
    except (ValueError, OverflowError, TypeError):
        return None
    if a != b:  # 年 / 月 / 日有缺省，不可信
        return None
    return a.isoformat()


def _clean_author(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    s = " ".join(value.split())
    s = _AUTHOR_PREFIX_RE.sub("", s).strip()
    if not s or len(s) > 100 or s.lower().startswith(("http://", "https://")):
        return None
    return s


def _meta_map(root) -> dict[str, str]:
    metas: dict[str, str] = {}
    for m in root.iter("meta"):
        content = (m.get("content") or "").strip()
        if not content:
            continue
        for attr in ("name", "property", "itemprop", "http-equiv"):
            key = (m.get(attr) or "").strip().lower()
            if key and key not in metas:
                metas[key] = content
    return metas


def _ld_objects(root) -> Iterator[dict]:
    def walk(obj) -> Iterator[dict]:
        if isinstance(obj, list):
            for o in obj:
                yield from walk(o)
        elif isinstance(obj, dict):
            yield obj
            if "@graph" in obj:
                yield from walk(obj["@graph"])

    for s in root.xpath("//script[@type='application/ld+json']"):
        try:
            data = json.loads(s.text or "")
        except (ValueError, TypeError):
            continue
        yield from walk(data)


def _ld_author(obj: dict) -> Optional[str]:
    a = obj.get("author")
    names: list[str] = []
    for x in a if isinstance(a, list) else [a]:
        if isinstance(x, str):
            names.append(x)
        elif isinstance(x, dict) and isinstance(x.get("name"), str):
            names.append(x["name"])
    return _clean_author(", ".join(n for n in names if n.strip())) if names else None


def _select_text(root, selectors: Sequence[str]) -> Optional[str]:
    for sel in selectors:
        try:
            matches = CSSSelector(sel)(root)
        except Exception:
            continue
        for m in matches:
            text = " ".join("".join(m.itertext()).split())
            if text:
                return text
    return None


def _extract_meta(
    root,
    scope,
    blocks: Sequence[Block],
    url: str,
    author_selectors: Sequence[str],
) -> DocMeta:
    metas = _meta_map(root)

    title: Optional[str] = None
    t_el = root.find(".//title")
    if t_el is not None:
        title = " ".join("".join(t_el.itertext()).split()) or None
    if not title:
        title = " ".join((metas.get("og:title") or metas.get("twitter:title") or "").split()) or None
    if not title:
        first = next((b for b in blocks if isinstance(b, Heading)), None)
        title = first.text if first else None

    ld = list(_ld_objects(root))

    author = _clean_author(_select_text(root, author_selectors)) if author_selectors else None
    if not author:
        for k in _AUTHOR_META_KEYS:
            author = _clean_author(metas.get(k))
            if author:
                break
    if not author:
        for obj in ld:
            author = _ld_author(obj)
            if author:
                break
    if not author:
        els = root.xpath("//*[@itemprop='author' and not(self::meta)] | //a[@rel='author']")
        for e in els:
            author = _clean_author(" ".join("".join(e.itertext()).split()))
            if author:
                break

    published: Optional[str] = None
    for k in _DATE_META_KEYS:
        published = _to_iso(metas.get(k))
        if published:
            break
    if not published:
        for obj in ld:
            dp = obj.get("datePublished")
            published = _to_iso(dp if isinstance(dp, str) else None)
            if published:
                break
    if not published:
        scopes = [scope, root] if scope is not None else [root]
        for sc in scopes:
            for t in sc.iter("time"):
                published = _to_iso(t.get("datetime"))
                if published:
                    break
            if published:
                break

    host: Optional[str] = None
    try:
        host = urlsplit(url).hostname
    except ValueError:
        host = None
    return DocMeta(
        title=title,
        author=author,
        published_at=published,
        source_url=url or None,
        source_site=host.lower() if host else None,
    )


# ---------------------------------------------------------------- 入口


def body_char_count(blocks: Iterable[Block]) -> int:
    """正文去空白后的字符数（标题、段落、列表项、表格单元格与代码文本之和）。"""

    def n(s: str) -> int:
        return sum(len(w) for w in s.split())

    def list_n(lb: ListBlock) -> int:
        return sum(n(i.text) + (list_n(i.children) if i.children else 0) for i in lb.items)

    total = 0
    for b in blocks:
        if isinstance(b, (Heading, Paragraph)):
            total += n(b.text)
        elif isinstance(b, ListBlock):
            total += list_n(b)
        elif isinstance(b, Table):
            total += sum(n(c) for c in b.header) + sum(n(c) for r in b.rows for c in r)
        elif isinstance(b, CodeBlock):
            total += n(b.code)
    return total


def _largest(els: Iterable) -> Optional[object]:
    best, best_len = None, 0
    for e in els:
        ln = _text_len(e)
        if ln > best_len:
            best, best_len = e, ln
    return best


def _candidates(walker: _Walker, root, selectors: Sequence[str]) -> Iterator[object]:
    """按优先级产出候选正文节点（站点选择器命中的节点不做噪声自检）。"""
    for sel in selectors:
        walker.tick()
        try:
            matches = CSSSelector(sel)(root)
        except Exception:
            continue
        el = _largest(matches)
        if el is not None:
            yield el
    for xp in ("//article", "//main", "//*[@role='main']"):
        walker.tick()
        el = _largest(e for e in root.xpath(xp) if not walker.in_noise(e))
        if el is not None:
            yield el
    walker.tick()
    frag = _readability_fragment(root)
    if frag is not None:
        yield frag
    body = root.find(".//body")
    yield body if body is not None else root


def _readability_fragment(root):
    try:
        from readability import Document as ReadabilityDocument

        html = lxml.html.tostring(root, encoding="unicode")
        summary = ReadabilityDocument(html).summary(html_partial=True)
        return lxml.html.fragment_fromstring(summary, create_parent="div")
    except Exception:
        return None


def parse_html(
    raw: bytes,
    headers: Optional[Mapping[str, str]] = None,
    url: str = "",
    *,
    main_node_selectors: Sequence[str] = (),
    author_selectors: Sequence[str] = (),
    clock: Callable[[], float] = time.monotonic,
    timeout: float = PARSE_TIMEOUT_SECONDS,
) -> Document:
    """把抓取到的 HTML 解析为结构化 :class:`Document`。

    失败抛出 :class:`ParseError`（含 ``url`` 与 ``category``）。``clock`` 可注入以便测试超时；
    ``timeout`` 为整个解析（解码、定位、走查）的时限，默认 30 秒。
    """
    deadline = clock() + timeout
    walker = _Walker(clock, deadline, url)

    text = decode_html(raw, headers, url)
    walker.tick()
    try:
        root = lxml.html.document_fromstring(
            text.encode("utf-8"),
            parser=lxml.html.HTMLParser(encoding="utf-8", remove_comments=True, remove_pis=True),
        )
    except (lxml.etree.ParserError, lxml.etree.XMLSyntaxError, ValueError) as exc:
        raise ParseError(url, ParseErrorCategory.NO_CONTENT, f"HTML 无法解析：{exc}") from exc

    best_blocks: list[Block] = []
    best_count = -1
    best_scope = None
    seen: set[int] = set()
    try:
        for node in _candidates(walker, root, tuple(main_node_selectors)):
            if id(node) in seen:
                continue
            seen.add(id(node))
            walker.tick()
            blocks = walker.blocks_of(node)
            count = body_char_count(blocks)
            if count > best_count:
                best_blocks, best_count, best_scope = blocks, count, node
            if count >= MIN_BODY_CHARS:
                break
    except RecursionError as exc:
        raise ParseError(url, ParseErrorCategory.NO_CONTENT, "HTML 嵌套过深") from exc

    if not best_blocks or best_count <= 0:
        raise ParseError(url, ParseErrorCategory.NO_CONTENT, "未能定位到正文")
    if best_count < MIN_BODY_CHARS:
        raise ParseError(
            url, ParseErrorCategory.TOO_SHORT, f"正文去空白后仅 {best_count} 个字符（少于 {MIN_BODY_CHARS}）"
        )

    meta = _extract_meta(root, best_scope, best_blocks, url, tuple(author_selectors))
    return Document(blocks=tuple(best_blocks), meta=meta)
