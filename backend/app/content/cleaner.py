"""文本清洗 Content_Cleaner（设计 5.3「文本清洗」，需求 22.4 – 22.9、22.15）。

``clean_document(doc, cfg)`` 对**代码块以外**的文本依次执行：

1. 实体与标签：``html.unescape`` 解码后用 ``<!--.*?-->|</?[A-Za-z][^<>]*>`` 删除注释与标签，保留标签
   之间的文本，"解码—删除"反复至不变；不符合标签形式的 ``<`` / ``>``（如 ``a < b``）保留。
2. 空白：删除 U+200B / 200C / 200D / FEFF、U+00AD 以及除换行、制表符以外的控制字符；U+00A0、U+3000
   换成普通空格；连续空白（含换行、制表符）合并为一个空格并去首尾空白。
3. 噪声短语：段落 / 列表项 / 标题的全文（``casefold``）与噪声短语（去首尾空白后 ``casefold``）完全相同
   时删除整个元素。表格单元格与代码块不受影响。

每段文本独立迭代到固定点（步骤 1 → 2 重复至不变，因此零宽字符拆开的实体 / 标签也会被还原并删除），
然后做元素级删除（空元素 / 噪声元素）与相邻同有序性顶层列表合并，结果是固定点：对已清洗的 Document
再次清洗得到等价 Document（幂等，需求 22.7）。清洗产物仍满足 ``validate_document``。

取舍
    * 空文本或噪声的列表项若带子列表，只删除该条目本身，子条目并入当前列表（与解析器一致，不丢文字）。
    * 表格不会因单元格清洗为空而删行 / 删表，保持行列结构（需求 22.4）。
    * ``meta`` 原样保留，不参与清洗。
    * ``clean_document`` 是纯变换，不因正文过短而失败；"正文过短"（需求 22.8）由
      :func:`ensure_min_body` / :func:`clean_for_ingest` 抛出 ``ParseError(TOO_SHORT)``，调用方计入"解析失败"。
    * 清洗过程中的任何意外错误统一包装为 :class:`CleaningError`（需求 22.15），调用方同样计入"解析失败"。

公开 API：:func:`clean_document`、:func:`clean_text`、:func:`clean_for_ingest`、:func:`ensure_min_body`、
:func:`content_hash`、:class:`CleaningError`。
"""

from __future__ import annotations

import hashlib
import html
import re
from typing import Optional

from app.content.document import (
    Block,
    CodeBlock,
    Document,
    Heading,
    ListBlock,
    ListItem,
    Paragraph,
    Table,
)
from app.content.parser import MIN_BODY_CHARS, ParseError, ParseErrorCategory, body_char_count
from app.settings.schema import CleaningSettings

__all__ = [
    "CleaningError",
    "clean_document",
    "clean_for_ingest",
    "clean_text",
    "content_hash",
    "ensure_min_body",
]

_MAX_TEXT_ROUNDS = 10_000

_TAG_RE = re.compile(r"<!--.*?-->|</?[A-Za-z][^<>]*>", re.DOTALL)

# 需要删除的字符：零宽字符、软连字符、除 \n \t 以外的控制字符（C0 与 U+007F – U+009F）
_DROP_CODEPOINTS = (
    {0x200B, 0x200C, 0x200D, 0xFEFF, 0x00AD}
    | (set(range(0x00, 0x20)) - {0x09, 0x0A})
    | set(range(0x7F, 0xA0))
)
_TRANSLATE = {cp: None for cp in _DROP_CODEPOINTS}
_TRANSLATE.update({0x00A0: " ", 0x3000: " "})


class CleaningError(Exception):
    """清洗过程中发生的意外错误；调用方应将该页面计入"解析失败"（需求 22.15）。"""

    def __init__(self, detail: str = "", url: str = "") -> None:
        self.url = url
        self.detail = detail
        msg = "清洗失败"
        if url:
            msg += f" {url}"
        if detail:
            msg += f"：{detail}"
        super().__init__(msg)


# ---------------------------------------------------------------- 文本


def _strip_entities_and_tags(s: str) -> str:
    """解码实体、删除标签，反复至不变。"""
    for _ in range(_MAX_TEXT_ROUNDS):
        t = _TAG_RE.sub("", html.unescape(s))
        if t == s:
            return s
        s = t
    raise CleaningError("实体 / 标签处理未能收敛")


def _normalize_ws(s: str) -> str:
    return " ".join(s.translate(_TRANSLATE).split())


def clean_text(text: str) -> str:
    """对单段文本执行"实体与标签 → 空白规范化"并迭代到固定点（不含噪声短语判断）。"""
    s = text
    for _ in range(_MAX_TEXT_ROUNDS):
        t = _normalize_ws(_strip_entities_and_tags(s))
        if t == s:
            return s
        s = t
    raise CleaningError("文本清洗未能收敛")


# ---------------------------------------------------------------- 块


def _noise_set(cfg: Optional[CleaningSettings]) -> frozenset[str]:
    phrases = (cfg if cfg is not None else CleaningSettings()).noise_phrases
    return frozenset(p.strip().casefold() for p in phrases if p.strip())


def _clean_items(lb: ListBlock, noise: frozenset[str]) -> list[ListItem]:
    out: list[ListItem] = []
    for item in lb.items:
        text = clean_text(item.text)
        kids = _clean_items(item.children, noise) if item.children is not None else []
        if not text or text.casefold() in noise:
            out.extend(kids)  # 删除该条目，子条目并入当前列表
        else:
            children = ListBlock(item.children.ordered, tuple(kids)) if kids else None  # type: ignore[union-attr]
            out.append(ListItem(text, children))
    return out


def _clean_block(b: Block, noise: frozenset[str]) -> Optional[Block]:
    if isinstance(b, CodeBlock):
        return b  # 代码块不被读写
    if isinstance(b, (Heading, Paragraph)):
        text = clean_text(b.text)
        if not text or text.casefold() in noise:
            return None
        return Heading(b.level, text) if isinstance(b, Heading) else Paragraph(text)
    if isinstance(b, ListBlock):
        items = _clean_items(b, noise)
        return ListBlock(b.ordered, tuple(items)) if items else None
    if isinstance(b, Table):
        return Table(
            tuple(clean_text(c) for c in b.header),
            tuple(tuple(clean_text(c) for c in row) for row in b.rows),
        )
    raise CleaningError(f"未知块类型 {type(b).__name__}")


def _merge_adjacent_lists(blocks: list[Block]) -> list[Block]:
    """相邻同有序性的顶层列表合并（条目拼接）；有序性不同的保持原样。"""
    out: list[Block] = []
    for b in blocks:
        if isinstance(b, ListBlock) and out and isinstance(out[-1], ListBlock) and out[-1].ordered == b.ordered:
            out[-1] = ListBlock(b.ordered, out[-1].items + b.items)
        else:
            out.append(b)
    return out


# ---------------------------------------------------------------- 公开 API


def clean_document(doc: Document, cfg: Optional[CleaningSettings] = None) -> Document:
    """清洗 Document（见模块说明）。``cfg`` 为 ``None`` 时使用默认噪声短语。

    意外错误统一抛出 :class:`CleaningError`。
    """
    url = doc.meta.source_url or "" if isinstance(doc, Document) else ""
    try:
        noise = _noise_set(cfg)
        cleaned: list[Block] = []
        for b in doc.blocks:
            nb = _clean_block(b, noise)
            if nb is not None:
                cleaned.append(nb)
        return Document(tuple(_merge_adjacent_lists(cleaned)), doc.meta)
    except CleaningError as e:
        raise CleaningError(e.detail, url) from e
    except Exception as e:  # noqa: BLE001 - 需求 22.15：任何错误都归为清洗失败
        raise CleaningError(f"{type(e).__name__}: {e}", url) from e


def ensure_min_body(doc: Document, url: str = "") -> None:
    """正文（去空白）少于 ``MIN_BODY_CHARS`` 字符时抛出 ``ParseError(TOO_SHORT)``（需求 22.8）。"""
    n = body_char_count(doc.blocks)
    if n < MIN_BODY_CHARS:
        raise ParseError(
            url or (doc.meta.source_url or ""),
            ParseErrorCategory.TOO_SHORT,
            f"清洗后正文 {n} 个字符，少于 {MIN_BODY_CHARS}",
        )


def clean_for_ingest(doc: Document, cfg: Optional[CleaningSettings] = None) -> Document:
    """入库前清洗：:func:`clean_document` + :func:`ensure_min_body`。

    抛出 ``CleaningError``（清洗出错）或 ``ParseError``（正文过短），均计入"解析失败"。
    """
    cleaned = clean_document(doc, cfg)
    ensure_min_body(cleaned)
    return cleaned


def content_hash(markdown: str) -> str:
    """规范化 Markdown 正文的 SHA-256（UTF-8 字节），十六进制小写 64 位。"""
    return hashlib.sha256(markdown.encode("utf-8", errors="surrogatepass")).hexdigest()
