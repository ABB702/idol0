"""属性 10：切分边界位置。

块单元（标题、段落、列表、表格、代码块）以空行分隔；测试用的正文由这些块直接拼接而成，
因此块单元边界即各块长度的前缀和，不依赖被测 Chunker 的内部划分。

- 所有块单元都不超过对应上限时，Parent / Child 的边界都落在块单元边界上；
- 存在超长段落时，其内部的拆分点位于句末标点（``。！？.!?``）或换行之后，
  只有该拆分点所在片段内没有任何此类位置时才按字符数硬切。

**Validates: Requirements 7.2**
"""

from __future__ import annotations

from itertools import accumulate

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.content.chunker import ChunkConfig, chunk_document

# ---------------------------------------------------------------- 策略


@st.composite
def configs(draw: st.DrawFn) -> ChunkConfig:
    parent_max = draw(st.integers(min_value=500, max_value=8000))
    child_max = draw(st.integers(min_value=100, max_value=min(2000, parent_max - 1)))
    overlap = draw(st.integers(min_value=0, max_value=child_max // 2))
    return ChunkConfig(parent_max=parent_max, child_max=child_max, overlap=overlap)


_NONSPACE = "字a我"
_DENSE = "我们的知识库问答系统切分测试内容，。！？、abcdefg hij.klm!no? pqr,stu"
_SPARSE = "字a"  # 无任何断点，迫使硬切
_MIXED = "字a。 \t.!"
_ALPHABETS = st.sampled_from([_DENSE, _SPARSE, _MIXED])
_LANGS = st.sampled_from(["", "python", "js", " bash", "json title=x"])
_FENCES = st.sampled_from(["```", "~~~", "````"])


@st.composite
def _text_block(
    draw: st.DrawFn, cap: int, kind: str, alphabet: str, max_line: int, long_lines: bool = False
) -> str:
    """段落 / 列表 / 表格块：每行非空白，块以空行结尾，总长不超过 ``cap``（cap >= 50）。"""
    pre, suf = {"para": ("", ""), "list": ("- ", ""), "table": ("|", "|")}[kind]
    overhead = len(pre) + len(suf) + 1  # 行尾换行
    budget = cap - 1  # 块末尾的空行
    lines: list[str] = []
    used = 0
    for _ in range(draw(st.integers(1, 4))):
        room = min(max_line, budget - used - overhead)
        if room < 1:
            break
        first = draw(st.text(alphabet=_NONSPACE, min_size=1, max_size=1))
        if long_lines:
            # 由重复片段拼出长行（Hypothesis 默认生成的文本很短，无法逼近 child_max）
            pieces = draw(st.lists(st.text(alphabet=alphabet, min_size=1, max_size=40), min_size=1, max_size=5))
            reps = draw(st.integers(1, 120))
            rest = ("".join(pieces) * reps)[: room - 1]
        else:
            rest = draw(st.text(alphabet=alphabet, max_size=room - 1))
        line = pre + first + rest + suf + "\n"
        lines.append(line)
        used += len(line)
    return "".join(lines) + "\n"


@st.composite
def _heading_block(draw: st.DrawFn, cap: int) -> str:
    n = draw(st.integers(1, 6))
    text = draw(st.text(alphabet="标题abc", min_size=1, max_size=min(30, cap - n - 3)))
    return "#" * n + " " + text + "\n\n"


@st.composite
def _code_block(draw: st.DrawFn, cap: int) -> str:
    fence = draw(_FENCES)
    lang = draw(_LANGS)
    head = f"{fence}{lang}\n"
    tail = f"{fence}\n\n"
    budget = cap - len(head) - len(tail) - 1  # 预留 body 末尾换行
    seed = draw(st.text(alphabet="abc xyz_(){}=;\n", min_size=1, max_size=30))
    body = (seed * draw(st.integers(0, 60)))[: max(budget, 0)]
    if body and not body.endswith("\n"):
        body += "\n"
    return head + body + tail


@st.composite
def small_blocks(draw: st.DrawFn, cap: int) -> list[str]:
    """每个块（含末尾空行）都不超过 ``cap`` 的块序列。"""
    kinds = st.sampled_from(["heading", "para", "list", "table", "code"])
    out: list[str] = []
    for _ in range(draw(st.integers(0, 14))):
        kind = draw(kinds)
        if kind == "heading":
            out.append(draw(_heading_block(cap)))
        elif kind == "code":
            out.append(draw(_code_block(cap)))
        else:
            out.append(draw(_text_block(cap, kind, draw(_ALPHABETS), cap, draw(st.booleans()))))
    return out


@st.composite
def long_text_blocks(draw: st.DrawFn) -> list[str]:
    """含超长段落 / 列表 / 表格的块序列（不含代码块），长度远超 child_max。"""
    out: list[str] = []
    for _ in range(draw(st.integers(1, 8))):
        kind = draw(st.sampled_from(["heading", "para", "para", "list", "table"]))
        if kind == "heading":
            out.append(draw(_heading_block(100)))
        else:
            out.append(draw(_text_block(draw(st.sampled_from([200, 1000, 4000])), kind, draw(_ALPHABETS), 3000, True)))
    return out


_SETTINGS = settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

_BREAKS = "。！？.!?\n"


def _unit_bounds(blocks: list[str]) -> set[int]:
    return {0, *accumulate(len(b) for b in blocks)}


def _is_valid_cut(md: str, prev: int, cut: int) -> bool:
    """拆分点 ``cut`` 紧跟在句末标点 / 换行之后，或 ``[prev, cut)`` 内没有任何此类位置（硬切）。"""
    if md[cut - 1] in _BREAKS:
        return True
    return not any(ch in _BREAKS for ch in md[prev:cut])


# ---------------------------------------------------------------- 属性


@_SETTINGS
@given(data=st.data(), cfg=configs())
def test_parent_boundaries_on_unit_boundaries(data: st.DataObject, cfg: ChunkConfig) -> None:
    # Feature: knowledge-agent-app, Property 10: 切分边界位置
    blocks = data.draw(small_blocks(min(cfg.parent_max, 1500)))
    md = "".join(blocks)
    units = _unit_bounds(blocks)
    plan = chunk_document(md, cfg)

    for p in plan.parents:
        assert p.start in units and p.end in units, (p.start, p.end)


@_SETTINGS
@given(data=st.data(), cfg=configs())
def test_all_boundaries_on_unit_boundaries_when_units_fit_child(
    data: st.DataObject, cfg: ChunkConfig
) -> None:
    # Feature: knowledge-agent-app, Property 10: 切分边界位置
    # 每个块都不超过 Child 自有文本上限（child_max - overlap）：Parent 与 Child 边界均在块边界上
    blocks = data.draw(small_blocks(max(cfg.child_max - cfg.overlap, 50)))
    md = "".join(blocks)
    units = _unit_bounds(blocks)
    plan = chunk_document(md, cfg)

    for p in plan.parents:
        assert p.start in units and p.end in units, (p.start, p.end)
        for c in p.children:
            assert c.start in units and c.end in units, (c.start, c.end)


@_SETTINGS
@given(blocks=long_text_blocks(), cfg=configs())
def test_oversized_text_splits_after_break_or_hard_cut(
    blocks: list[str], cfg: ChunkConfig
) -> None:
    # Feature: knowledge-agent-app, Property 10: 切分边界位置
    md = "".join(blocks)
    units = _unit_bounds(blocks)
    plan = chunk_document(md, cfg)

    # Parent 层：非块边界的拆分点，相对上一个 Parent 边界检查
    p_bounds = [p.start for p in plan.parents] + [len(md)]
    for prev, cut in zip(p_bounds, p_bounds[1:]):
        if cut not in units:
            assert _is_valid_cut(md, prev, cut), ("parent", prev, cut)

    # Child 层：Parent 内相邻 Child 之间的拆分点（Parent 边界已在上面检查）
    for p in plan.parents:
        c_bounds = [c.start for c in p.children] + [p.end]
        for prev, cut in zip(c_bounds, c_bounds[1:-1]):
            if cut not in units:
                assert _is_valid_cut(md, prev, cut), ("child", prev, cut)


# ---------------------------------------------------------------- 示例


def test_example_sentence_split_prefers_punctuation() -> None:
    cfg = ChunkConfig(parent_max=500, child_max=100, overlap=0)
    sentence = "这是一个句子，" + "字" * 20 + "。"  # 28 字符
    md = sentence * 10 + "\n\n"
    plan = chunk_document(md, cfg)
    for p in plan.parents:
        for c in p.children[:-1]:
            assert md[c.end - 1] in _BREAKS


def test_example_hard_cut_without_break() -> None:
    cfg = ChunkConfig(parent_max=500, child_max=100, overlap=0)
    md = "字" * 1200
    plan = chunk_document(md, cfg)
    assert [len(p.content) for p in plan.parents] == [500, 500, 200]
    assert all(len(c.content) <= 100 for p in plan.parents for c in p.children)
