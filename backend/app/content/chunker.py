"""Chunker：把规范化 Markdown 正文切分为 Parent / Child 两级块（设计 5.4，需求 7.1–7.4、7.7–7.9）。

公开 API
    * :class:`ChunkConfig`：切分配置（继承 ``app.settings.schema.ChunkingSettings``，默认值一致），
      构造时即校验取值范围，非法抛 ``ValueError``。
    * :func:`chunk_document`：``chunk_document(markdown, cfg=None) -> ChunkPlan``。

算法概要（所有长度、偏移均为 Unicode 码点，偏移为相对整篇正文的绝对偏移）
    1. **块单元划分**：逐行扫描，识别围栏代码块（原子单元）、ATX 标题行、以空行分隔的
       段落 / 列表 / 表格块；空行归入其前一个单元的末尾，单元首尾相接覆盖整个正文。
    2. **Parent**：按顺序贪心装填单元，总长不超过 ``parent_max``，Parent 之间无重叠。
    3. **Child**：在 Parent 内以同样方式装填；首个 Child 自有文本上限 ``child_max``，
       其后的 Child 自有文本上限 ``child_max - overlap``，并前置前一个 Child 自有文本末尾
       ``overlap_len = min(overlap, 前一个自有长度, child_max - 本自有长度)`` 个字符。
    4. **超长拆分**：放不进空块的单元被拆分——普通文本在句末标点（``。！？.!?``）或换行之后
       取窗口内最靠后的位置断开，窗口内没有这样的位置才按字符数硬切；代码块按行边界
       （换行之后）拆分，窗口内没有换行（单行超长）才在行内硬切。拆开的片段都是原文切片，
       不补围栏。长度不超过 ``child_max`` 的代码块完整放入同一个 Child（若前置重叠会使其
       超限，则该 Child 不再按 ``child_max - overlap`` 限长，重叠按上式自动缩减）。

边界约定
    * 空字符串：返回没有任何 Parent 的 ``ChunkPlan``（``parents == ()``）；覆盖性
      （拼接 == 正文）平凡成立。后续流水线应在此之前以"正文过短"拒绝这类文档。
    * 纯空白文档（仅空格 / 制表符 / 换行）：视为一个空白单元，得到 1 个 Parent 与至少 1 个
      Child，内容逐字符保留；长度超限时同样按换行 / 硬切拆分。
    * 开头的空行没有"前一个单元"，单独成为一个空白单元。
    * 未闭合的围栏代码块一直延伸到正文末尾；围栏识别只接受 0–3 个空格缩进的 ``` 或 ~~~
      （至少 3 个，闭合围栏的字符相同、数量不少于起始围栏，其后只能有空白）。
    * 只识别 ATX 标题（``# 标题``）；Setext 标题按普通段落处理。
    * 换行只认 ``\\n``（``\\r\\n`` 中的 ``\\r`` 留在行尾，不影响空行判定）。
    * ``code_langs`` 取 Child 的 ``content``（含前置重叠）所覆盖的代码块（含其片段）的语言标注，
      即围栏起始行信息串的第一个词；无语言标注的代码块不产生条目；按首次出现顺序去重。
    * 对设计"遇到标题单元时优先在标题前断开"的补充：因后继内容放不下而需要结束当前块时，若当前块
      以标题单元收尾（且块内不止这一个单元），则把该标题移到下一块，避免标题与其正文分离。
    * 为让"贪心装填"可预期，放不进当前块的单元（包括超长单元）总是先结束当前块，再在新块里
      装填 / 拆分，因此块的边界总在单元边界（标题 / 段落边界）或超长拆分点上。
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from typing import Optional

from app.content.chunk_types import ChildChunkPlan, ChunkPlan, ParentChunkPlan
from app.settings.schema import (
    CHILD_MAX_RANGE,
    PARENT_MAX_RANGE,
    ChunkingSettings,
)

__all__ = ["ChunkConfig", "chunk_document"]


# --------------------------------------------------------------------------- 配置


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _validate_config(cfg: ChunkingSettings) -> None:
    """校验切分配置（需求 7.4）；非法抛 ``ValueError``，消息指明违规项。"""
    for name in ("parent_max", "child_max", "overlap"):
        if not _is_int(getattr(cfg, name)):
            raise ValueError(f"{name} 必须是整数: {getattr(cfg, name)!r}")
    p, c, o = cfg.parent_max, cfg.child_max, cfg.overlap
    if not PARENT_MAX_RANGE[0] <= p <= PARENT_MAX_RANGE[1]:
        raise ValueError(f"parent_max 必须在 {PARENT_MAX_RANGE[0]}–{PARENT_MAX_RANGE[1]} 之间: {p}")
    if not CHILD_MAX_RANGE[0] <= c <= CHILD_MAX_RANGE[1]:
        raise ValueError(f"child_max 必须在 {CHILD_MAX_RANGE[0]}–{CHILD_MAX_RANGE[1]} 之间: {c}")
    if not 0 <= o <= c // 2:
        raise ValueError(f"overlap 必须在 0–{c // 2}（child_max 的 50%）之间: {o}")
    if c >= p:
        raise ValueError(f"child_max({c}) 必须小于 parent_max({p})")


@dataclass(frozen=True)
class ChunkConfig(ChunkingSettings):
    """切分配置：``parent_max=1500, child_max=300, overlap=50``（与设置模块默认值同源）。

    构造时校验：Parent 500–8000、Child 100–2000、重叠 0 至 ``child_max`` 的 50%、
    且 ``child_max < parent_max``，否则抛 ``ValueError``。
    """

    def __post_init__(self) -> None:
        _validate_config(self)


# --------------------------------------------------------------------------- 块单元


@dataclass(frozen=True)
class _Atom:
    """正文中一段连续区间 ``[start, end)``；``kind`` 为 code / heading / text / blank。

    ``core_end`` 仅对 code 有意义：代码块本体（含围栏）的结束偏移，其后到 ``end`` 为尾随空行；
    其他种类恒等于 ``end``。
    """

    start: int
    end: int
    kind: str
    core_end: int

    @property
    def length(self) -> int:
        return self.end - self.start


_LINE_RE = re.compile(r"[^\n]*\n|[^\n]+")
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_FENCE_CLOSE_RE = re.compile(r"^ {0,3}(`+|~+)[ \t]*$")
_HEADING_RE = re.compile(r"^ {0,3}#{1,6}(?:[ \t]|$)")


def _fence_open(text: str) -> Optional[tuple[str, int, Optional[str]]]:
    """若该行是起始围栏，返回 (围栏字符, 围栏长度, 语言)。"""
    m = _FENCE_OPEN_RE.match(text)
    if not m:
        return None
    fence, info = m.group(1), m.group(2)
    if fence[0] == "`" and "`" in info:
        return None  # 反引号围栏的信息串不能含反引号，否则是行内代码
    words = info.split()
    return fence[0], len(fence), (words[0] if words else None)


def _split_units(md: str) -> tuple[list[_Atom], list[tuple[int, int, str]]]:
    """划分块单元；同时返回带语言标注的代码块区间 ``(start, core_end, lang)``。"""
    spans = [(m.start(), m.end(), m.group().rstrip("\r\n")) for m in _LINE_RE.finditer(md)]
    n = len(spans)
    blank = [not s[2].strip() for s in spans]
    units: list[_Atom] = []
    code_spans: list[tuple[int, int, str]] = []

    def skip_blanks(k: int) -> int:
        while k < n and blank[k]:
            k += 1
        return k

    i = skip_blanks(0)
    if i > 0:
        units.append(_Atom(0, spans[i - 1][1], "blank", spans[i - 1][1]))
    while i < n:
        text = spans[i][2]
        start = spans[i][0]
        fo = _fence_open(text)
        if fo is not None:
            ch, flen, lang = fo
            j = i + 1
            closed = False
            while j < n:
                cm = _FENCE_CLOSE_RE.match(spans[j][2])
                j += 1
                if cm and cm.group(1)[0] == ch and len(cm.group(1)) >= flen:
                    closed = True
                    break
            core_end = spans[j - 1][1]
            k = skip_blanks(j) if closed else j
            end = spans[k - 1][1]
            units.append(_Atom(start, end, "code", core_end))
            if lang:
                code_spans.append((start, core_end, lang))
        elif _HEADING_RE.match(text):
            k = skip_blanks(i + 1)
            end = spans[k - 1][1]
            units.append(_Atom(start, end, "heading", end))
        else:
            j = i + 1
            while j < n and not blank[j] and _fence_open(spans[j][2]) is None and not _HEADING_RE.match(spans[j][2]):
                j += 1
            k = skip_blanks(j)
            end = spans[k - 1][1]
            units.append(_Atom(start, end, "text", end))
        i = k
    return units, code_spans


# --------------------------------------------------------------------------- 装填与拆分

_TEXT_BREAKS = "。！？.!?\n"
_CODE_BREAKS = "\n"


def _find_cut(md: str, a: _Atom, window: int) -> int:
    """在 ``a`` 的前 ``window`` 个字符内选择断点（返回绝对偏移，``start < cut <= start+window``）。

    取窗口内最靠后的"断点字符之后"的位置；没有则硬切在窗口末尾。
    """
    wend = a.start + window
    breaks = _CODE_BREAKS if a.kind == "code" else _TEXT_BREAKS
    best = -1
    for ch in breaks:
        idx = md.rfind(ch, a.start, wend)
        if idx > best:
            best = idx
    return best + 1 if best >= 0 else wend


def _split_at(a: _Atom, cut: int) -> tuple[_Atom, _Atom]:
    head = _Atom(a.start, cut, a.kind, min(a.core_end, cut))
    if a.kind == "code" and cut >= a.core_end:
        rest = _Atom(cut, a.end, "blank", a.end)  # 代码本体之后只剩尾随空行
    else:
        rest = _Atom(cut, a.end, a.kind, a.core_end if a.kind == "code" else a.end)
    return head, rest


def _pack(
    md: str,
    atoms: list[_Atom],
    *,
    first_cap: int,
    next_cap: int,
    big_code_cap: int = 0,
) -> list[list[_Atom]]:
    """贪心装填：返回若干组首尾相接的原子，每组总长不超过对应上限。

    ``first_cap`` / ``next_cap`` 分别是第 1 组与其后各组的长度上限。``big_code_cap > 0`` 时，
    长度在 (cap, big_code_cap] 内的代码块（本体）作为新组的首个原子可完整放入，该组上限提升为
    ``big_code_cap``（Child 的重叠随之缩减）。
    """
    groups: list[list[_Atom]] = []
    cur: list[_Atom] = []
    cur_len = 0
    cur_cap = first_cap
    queue = deque(atoms)
    while queue:
        a = queue.popleft()
        if cur_len + a.length <= cur_cap:
            cur.append(a)
            cur_len += a.length
            continue
        if cur:  # 放不进当前块：结束当前块，在新块里重新处理
            if len(cur) > 1 and cur[-1].kind == "heading" and cur[-1].length <= next_cap:
                # 不让标题孤零零地留在块尾：改为在标题前断开，标题随其后内容进入下一块
                queue.appendleft(a)
                a = cur.pop()
            groups.append(cur)
            cur, cur_len, cur_cap = [], 0, next_cap
            queue.appendleft(a)
            continue
        # 当前块为空，单个原子仍放不下
        if a.kind == "code":
            eff = max(cur_cap, big_code_cap)
            core_len = a.core_end - a.start
            if core_len <= eff:
                if a.length <= eff:
                    cur.append(a)
                    cur_len = a.length
                    cur_cap = eff
                else:  # 代码本体能放下，尾随空行放不下：本体独立成原子
                    head, rest = _split_at(a, a.core_end)
                    queue.appendleft(rest)
                    queue.appendleft(head)
                continue
        head, rest = _split_at(a, _find_cut(md, a, cur_cap))
        queue.appendleft(rest)
        queue.appendleft(head)
    if cur:
        groups.append(cur)
    return groups


def _langs_in(
    spans: list[tuple[int, int, str]], ends: list[int], lo: int, hi: int
) -> tuple[str, ...]:
    """区间 ``[lo, hi)`` 内出现的代码块语言，按首次出现顺序去重。"""
    out: list[str] = []
    i = bisect_right(ends, lo)  # 第一个 end > lo 的代码块
    while i < len(spans) and spans[i][0] < hi:
        lang = spans[i][2]
        if lang not in out:
            out.append(lang)
        i += 1
    return tuple(out)


# --------------------------------------------------------------------------- 入口


def chunk_document(markdown: str, cfg: Optional[ChunkingSettings] = None) -> ChunkPlan:
    """把规范化 Markdown 切分为 :class:`ChunkPlan`（空字符串返回无 Parent 的计划）。

    ``cfg`` 缺省为默认配置；传入任何 ``ChunkingSettings``（含 ``ChunkConfig``）都会被校验，
    非法取值抛 ``ValueError``。
    """
    if cfg is None:
        cfg = ChunkConfig()
    _validate_config(cfg)
    if not markdown:
        return ChunkPlan(parents=())

    pm, cm, ov = cfg.parent_max, cfg.child_max, cfg.overlap
    units, code_spans = _split_units(markdown)
    code_ends = [s[1] for s in code_spans]

    parents: list[ParentChunkPlan] = []
    for pseq, pgroup in enumerate(_pack(markdown, units, first_cap=pm, next_cap=pm), start=1):
        p_start, p_end = pgroup[0].start, pgroup[-1].end
        children: list[ChildChunkPlan] = []
        prev_len = 0
        cgroups = _pack(markdown, pgroup, first_cap=cm, next_cap=cm - ov, big_code_cap=cm)
        for cseq, cgroup in enumerate(cgroups, start=1):
            c_start, c_end = cgroup[0].start, cgroup[-1].end
            own = c_end - c_start
            ovl = 0 if cseq == 1 else min(ov, prev_len, cm - own)
            children.append(
                ChildChunkPlan(
                    seq=cseq,
                    content=markdown[c_start - ovl : c_end],
                    start=c_start,
                    end=c_end,
                    overlap_len=ovl,
                    code_langs=_langs_in(code_spans, code_ends, c_start - ovl, c_end),
                )
            )
            prev_len = own
        parents.append(
            ParentChunkPlan(
                seq=pseq,
                content=markdown[p_start:p_end],
                start=p_start,
                end=p_end,
                children=tuple(children),
            )
        )
    return ChunkPlan(parents=tuple(parents))
