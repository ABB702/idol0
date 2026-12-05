"""英文技术标识符词项提取与 tsquery 构建（纯函数）。

对应需求 9.2 与设计 6.2「英文技术标识符」，并以任务 1.4 的探测结论
（docker/verify/probe_results.txt）为准：

- pg_jieba 会把带 ``-``、``.``、``_`` 的标识符拆开（``use_state`` -> ``use``、``state``；
  ``a.b.c`` -> ``b``、``c``），词典外的无法保持整词，因此由应用侧承担：
  提取标识符（小写）-> 作为 tsvector 字面量并入 ``tsv`` -> 查询侧作为精确词项。
- 驼峰标识符（``defineProps``、``ipcRenderer``）没有分隔符，由 jieba 的 eng 词元保留整词并转小写，
  不进入这里的正则。
- 从送入 jieba 的文本中剔除标识符时用单个空格替换，避免相邻文本被拼接成新词。
- tsquery 文本必须经 ``$n::tsquery`` 类型转换使用（不经过解析器），不得改用
  ``to_tsquery`` / ``plainto_tsquery``，否则 ``'v-model'`` 会被展开成 ``'v-model' <-> 'v' <-> 'model'``。

文档侧（写入 ``tsv``）与查询侧使用同一个提取函数 :func:`extract_identifiers`，保证词项一致。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import NamedTuple

# 任务 1.4 探测结论修订版：同时覆盖 '-'、'.'、'_' 及其混合形式。
# 使用 re.ASCII：中文字符不算 \w，"使用v-model指令" 中的标识符边界才能成立。
IDENTIFIER_PATTERN = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:[-._][A-Za-z0-9]+)+\b", re.ASCII)

MIN_IDENTIFIER_LENGTH = 4

# tsvector 的位置取值范围为 1–16383，超出会被截断为 16383。
MAX_POSITION = 16383

# tsvector / tsquery 单个词项的字节数上限为 2046（2^11 - 2），留出余量。
MAX_TERM_BYTES = 2000

_WHITESPACE_ONLY = re.compile(r"^\s*$")


class IdentifierSplit(NamedTuple):
    """标识符提取结果。"""

    identifiers: list[str]
    """按出现顺序排列的小写标识符（可重复，每次出现一项）。"""

    residual: str
    """剔除标识符后（以单个空格替换）送入 jieba 的文本。"""


def extract_identifiers(text: str) -> list[str]:
    """按出现顺序提取带 ``-`` / ``.`` / ``_`` 的英文技术标识符，转小写，总长至少 4。

    同一标识符多次出现时每次都保留（用于生成词频与位置）。
    """
    return split_identifiers(text).identifiers


def split_identifiers(text: str) -> IdentifierSplit:
    """提取标识符，并返回剔除标识符后的剩余文本。

    被提取的标识符（以及长度不足 4 而被忽略的匹配除外）在剩余文本中用单个空格替换；
    长度不足 4 的匹配（如 ``a.b``）不提取、也不剔除，仍交给 jieba 处理。
    """
    identifiers: list[str] = []
    pieces: list[str] = []
    last = 0
    for match in IDENTIFIER_PATTERN.finditer(text):
        token = match.group(0)
        if len(token) < MIN_IDENTIFIER_LENGTH or not _fits_term_limit(token):
            continue
        identifiers.append(token.lower())
        pieces.append(text[last : match.start()])
        pieces.append(" ")
        last = match.end()
    pieces.append(text[last:])
    return IdentifierSplit(identifiers, "".join(pieces))


def strip_identifiers(text: str) -> str:
    """返回剔除标识符后的文本（标识符被单个空格替换）。"""
    return split_identifiers(text).residual


def quote_lexeme(term: str) -> str:
    """把词项写成 tsvector / tsquery 字面量中的带引号形式：单引号包裹，转义 ``\\`` 与 ``'``。"""
    return "'" + term.replace("\\", "\\\\").replace("'", "''") + "'"


def build_tsvector_literal(identifiers: Iterable[str]) -> str:
    """把标识符序列（按出现顺序）生成 tsvector 字面量片段，如 ``'v-model':1,3 'a.b.c':2``。

    位置取标识符在序列中的出现序号（从 1 开始，上限 16383）；与 ``to_tsvector('jiebacfg', ...)``
    用 ``||`` 拼接时，PostgreSQL 会按左侧的最大位置平移右侧位置，因此不会与 jieba 词项冲突。
    ``cardinality(positions)`` 即该标识符的词频 tf。词项按首次出现顺序输出；空输入返回空字符串
    （``''::tsvector`` 是合法的空 tsvector）。
    """
    positions: dict[str, list[int]] = {}
    ordinal = 0
    for ident in identifiers:
        term = _clean_term(ident)
        if term is None:
            continue
        ordinal += 1
        pos = min(ordinal, MAX_POSITION)
        plist = positions.setdefault(term, [])
        if not plist or plist[-1] != pos:
            plist.append(pos)
    return " ".join(
        f"{quote_lexeme(term)}:{','.join(str(p) for p in plist)}" for term, plist in positions.items()
    )


def build_doc_tsv_parts(text: str) -> tuple[str, str]:
    """文档侧：返回 ``(送入 jieba 的文本, 标识符 tsvector 字面量)``。

    入库 SQL 形如 ``to_tsvector('jiebacfg', $1) || $2::tsvector``。
    """
    split = split_identifiers(text)
    return split.residual, build_tsvector_literal(split.identifiers)


def merge_query_terms(identifiers: Iterable[str], jieba_terms: Iterable[str]) -> list[str]:
    """合并查询词项：标识符（小写）在前，jieba 词项在后；去重保序，丢弃空白与不可入库的词项。

    ``jieba_terms`` 来自库内 ``to_tsvector('jiebacfg', <剔除标识符后的查询文本>)`` 的词项，
    已由 jieba 规范化（小写）；这里不再改写它们的大小写。
    """
    seen: set[str] = set()
    result: list[str] = []
    for raw in (*identifiers, *jieba_terms):
        term = _clean_term(raw)
        if term is None or term in seen:
            continue
        seen.add(term)
        result.append(term)
    return result


def build_tsquery(terms: Iterable[str]) -> str:
    """构建转义后的 tsquery 文本，词项之间用 ``|``，如 ``'v-model' | 'defineprops' | '组件'``。

    结果只能通过 ``$n::tsquery`` 类型转换使用。词项为空（或全为空白）时返回空字符串，
    调用方据此返回空列表而不是执行查询。
    """
    unique = merge_query_terms((), terms)
    return " | ".join(quote_lexeme(term) for term in unique)


def build_query_tsquery(identifiers: Iterable[str], jieba_terms: Iterable[str]) -> tuple[list[str], str]:
    """查询侧便捷函数：返回 ``(词项列表, tsquery 文本)``，词项列表即 BM25 SQL 的 ``$1``。"""
    terms = merge_query_terms(identifiers, jieba_terms)
    return terms, build_tsquery(terms)


def _fits_term_limit(term: str) -> bool:
    return len(term.encode("utf-8")) <= MAX_TERM_BYTES


def _clean_term(term: object) -> str | None:
    """校验词项：必须是非空白字符串、不含 NUL、字节数不超限；否则返回 None。"""
    if not isinstance(term, str) or _WHITESPACE_ONLY.match(term) or "\x00" in term:
        return None
    if not _fits_term_limit(term):
        return None
    return term
