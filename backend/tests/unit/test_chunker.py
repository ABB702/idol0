"""Chunker 单元测试（任务 5.16；需求 7.1–7.4、7.7–7.9）。"""

from __future__ import annotations

import pytest

from app.content.chunk_types import ChunkPlan
from app.content.chunker import ChunkConfig, chunk_document
from app.settings.schema import ChunkingSettings


def check(md: str, plan: ChunkPlan, cfg: ChunkConfig) -> None:
    errs = plan.check_invariants(md, parent_max=cfg.parent_max, child_max=cfg.child_max, overlap=cfg.overlap)
    assert errs == []


def run(md: str, parent_max: int = 500, child_max: int = 100, overlap: int = 20) -> tuple[ChunkPlan, ChunkConfig]:
    cfg = ChunkConfig(parent_max=parent_max, child_max=child_max, overlap=overlap)
    plan = chunk_document(md, cfg)
    check(md, plan, cfg)
    return plan, cfg


# ------------------------------------------------------------------ 配置


def test_default_config_matches_settings_defaults() -> None:
    base = ChunkingSettings()
    cfg = ChunkConfig()
    assert (cfg.parent_max, cfg.child_max, cfg.overlap) == (base.parent_max, base.child_max, base.overlap)
    assert (cfg.parent_max, cfg.child_max, cfg.overlap) == (1500, 300, 50)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(parent_max=499),
        dict(parent_max=8001),
        dict(child_max=99),
        dict(child_max=2001, parent_max=8000),
        dict(overlap=-1),
        dict(overlap=151),  # > 300 的 50%
        dict(parent_max=500, child_max=500, overlap=0),  # child_max 必须小于 parent_max
        dict(parent_max=600, child_max=700),
        dict(parent_max=True),
        dict(child_max=300.0),
    ],
)
def test_invalid_config_raises(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ChunkConfig(**kwargs)


def test_boundary_config_accepted_and_foreign_settings_validated() -> None:
    ChunkConfig(parent_max=500, child_max=100, overlap=50)
    ChunkConfig(parent_max=8000, child_max=2000, overlap=1000)
    with pytest.raises(ValueError):
        chunk_document("x", ChunkingSettings(parent_max=100, child_max=50, overlap=0))


# ------------------------------------------------------------------ 边界情形


def test_empty_document_has_no_parents() -> None:
    plan, _ = run("")
    assert plan.parents == ()


def test_whitespace_only_documents_are_covered() -> None:
    for md in [" ", "\n", "\n\n  \t\n", " " * 1234, "\n" * 700]:
        plan, _ = run(md)
        assert len(plan.parents) >= 1 and plan.child_count() >= 1


def test_short_document_single_parent_single_child() -> None:
    md = "# 标题\n\n一段话。\n"
    plan, cfg = run(md, 1500, 300, 50)
    assert len(plan.parents) == 1
    child = plan.parents[0].children[0]
    assert len(plan.parents[0].children) == 1
    assert (child.seq, child.start, child.end, child.overlap_len, child.content) == (1, 0, len(md), 0, md)


def test_leading_blank_lines_and_crlf_and_no_trailing_newline() -> None:
    for md in ["\n\n# T\n\n正文", "a\r\n\r\nb\r\n", "no newline at end"]:
        run(md)


# ------------------------------------------------------------------ 标题 / 段落边界


def test_parent_boundary_at_heading_and_paragraph() -> None:
    sec1 = "# 第一节\n\n" + ("甲" * 200) + "\n\n"
    sec2 = "# 第二节\n\n" + ("乙" * 200) + "\n\n"
    sec3 = "# 第三节\n\n" + ("丙" * 200) + "\n"
    md = sec1 + sec2 + sec3
    plan, _ = run(md, parent_max=500, child_max=300, overlap=50)
    # 每节约 210 字符：两节 (~420) 放入一个 Parent，第三节装不下，在标题前断开
    assert [p.content for p in plan.parents] == [sec1 + sec2, sec3]


def test_child_boundaries_are_unit_boundaries_when_units_fit() -> None:
    paras = [f"第{i}段" + "字" * 30 for i in range(6)]
    md = "\n\n".join(paras) + "\n"
    plan, _ = run(md, parent_max=500, child_max=100, overlap=10)
    unit_starts = {0}
    pos = 0
    for p in paras:
        unit_starts.add(pos)
        pos += len(p) + 2
    unit_starts.add(len(md))
    for parent in plan.parents:
        for c in parent.children:
            assert c.start in unit_starts and c.end in unit_starts


def test_parent_children_start_at_parent_start() -> None:
    md = "\n\n".join("段落%d" % i + "字" * 90 for i in range(12))
    plan, _ = run(md, parent_max=500, child_max=100, overlap=10)
    for p in plan.parents:
        assert p.children[0].start == p.start and p.children[0].overlap_len == 0
        assert p.children[-1].end == p.end


# ------------------------------------------------------------------ 超长段落


def test_long_paragraph_split_after_sentence_punctuation() -> None:
    sentence = "这是一个句子，" + "字" * 20 + "。"  # 长度 28
    md = sentence * 40 + "\n"
    plan, cfg = run(md, parent_max=500, child_max=100, overlap=0)
    assert plan.child_count() > 5
    for parent in plan.parents:
        # Parent 边界（除末尾）都在句末标点之后
        if parent.end != len(md):
            assert md[parent.end - 1] in "。！？.!?\n"
        for c in parent.children:
            if c.end != parent.end:
                assert md[c.end - 1] in "。！？.!?\n"


def test_ascii_sentence_and_newline_split() -> None:
    md = ("Hello world. How are you? Fine!\n" * 20)
    plan, _ = run(md, parent_max=500, child_max=100, overlap=0)
    for parent in plan.parents:
        for c in parent.children:
            if c.end != len(md):
                assert md[c.end - 1] in ".!?\n"


def test_long_paragraph_without_punctuation_is_hard_cut() -> None:
    md = "字" * 1000
    plan, cfg = run(md, parent_max=500, child_max=100, overlap=20)
    assert [len(p.content) for p in plan.parents] == [500, 500]
    first = plan.parents[0].children
    assert len(first[0].content) == 100 and first[0].overlap_len == 0
    assert all(len(c.content) <= 100 for p in plan.parents for c in p.children)


# ------------------------------------------------------------------ 重叠与顺序号


def test_overlap_text_and_length() -> None:
    md = "\n\n".join(chr(0x4E00 + i) * 60 for i in range(10)) + "\n"
    plan, cfg = run(md, parent_max=2000, child_max=100, overlap=20)
    kids = plan.parents[0].children
    assert len(kids) >= 5
    assert kids[0].overlap_len == 0
    for prev, c in zip(kids, kids[1:]):
        assert c.overlap_len == 20
        assert c.overlap_text == prev.own_text[-20:]
        assert c.content == md[c.start - 20 : c.end]
        assert len(c.own_text) <= 100 - 20


def test_overlap_never_crosses_parent_boundary() -> None:
    md = "字" * 2000
    plan, _ = run(md, parent_max=500, child_max=100, overlap=50)
    assert len(plan.parents) == 4
    for p in plan.parents:
        assert p.children[0].overlap_len == 0
        assert p.children[0].start == p.start


def test_zero_overlap() -> None:
    plan, _ = run("字" * 900, 500, 100, 0)
    assert all(c.overlap_len == 0 for p in plan.parents for c in p.children)


def test_sequence_numbers_are_consecutive() -> None:
    md = "\n\n".join("段落%d。" % i + "字" * 80 for i in range(40))
    plan, _ = run(md, 500, 100, 20)
    assert len(plan.parents) > 3
    assert [p.seq for p in plan.parents] == list(range(1, len(plan.parents) + 1))
    for p in plan.parents:
        assert [c.seq for c in p.children] == list(range(1, len(p.children) + 1))


# ------------------------------------------------------------------ 代码块


def test_code_block_that_fits_is_kept_whole_in_one_child() -> None:
    code = "```python\n" + "x = 1\n" * 12 + "```\n"  # 约 82 字符
    md = "前文" + "字" * 50 + "\n\n" + code + "\n后文" + "字" * 50 + "\n"
    plan, cfg = run(md, parent_max=1000, child_max=100, overlap=20)
    cs, ce = md.index("```python"), md.index("```\n", md.index("x = 1")) + 3
    holders = [c for p in plan.parents for c in p.children if c.start <= cs and c.end >= ce]
    assert len(holders) == 1
    assert holders[0].code_langs == ("python",)


def test_code_block_overlap_shrinks_so_child_stays_within_limit() -> None:
    # 代码块 90 字符，child_max=100、overlap=20：不能照常带 20 字符重叠 + 90 字符自有文本
    code = "```js\n" + "a" * 79 + "\n```\n"
    assert len(code) == 90
    md = "字" * 50 + "\n\n" + code
    plan, cfg = run(md, parent_max=1000, child_max=100, overlap=20)
    kids = plan.parents[0].children
    last = kids[-1]
    assert last.own_text == code
    assert last.overlap_len == 10  # min(overlap, child_max - 自有长度)
    assert len(last.content) == 100
    assert last.code_langs == ("js",)


def test_oversized_code_block_split_on_line_boundaries() -> None:
    lines = [f"line_{i:03d} = {i}" for i in range(40)]  # 每行 14–15 字符
    md = "```python\n" + "\n".join(lines) + "\n```\n"
    plan, cfg = run(md, parent_max=2000, child_max=100, overlap=0)
    kids = plan.parents[0].children
    assert len(kids) > 3
    for c in kids:
        if c.end != len(md):
            assert md[c.end - 1] == "\n"  # 在行边界断开
        assert c.code_langs == ("python",)  # 每个片段都保留语言标注
    assert "".join(c.own_text for c in kids) == md  # 片段为原文切片，不补围栏
    assert kids[1].content.startswith("line_")


def test_single_overlong_code_line_is_cut_inside_line() -> None:
    md = "```sh\n" + "a" * 250 + "\n```\n"
    plan, cfg = run(md, parent_max=2000, child_max=100, overlap=0)
    kids = plan.parents[0].children
    assert len(kids) >= 3
    assert all(len(c.content) <= 100 for c in kids)
    assert all(c.code_langs == ("sh",) for c in kids)


def test_code_langs_dedup_and_order_and_no_lang() -> None:
    md = "```py\na\n```\n\n```\nplain\n```\n\n```js\nb\n```\n\n```py\nc\n```\n"
    plan, _ = run(md, parent_max=500, child_max=200, overlap=0)
    assert len(plan.parents) == 1 and len(plan.parents[0].children) == 1
    assert plan.parents[0].children[0].code_langs == ("py", "js")


def test_code_lang_info_string_first_word_and_tilde_fence() -> None:
    md = "~~~rust ignore\nfn main() {}\n~~~\n"
    plan, _ = run(md)
    assert plan.parents[0].children[0].code_langs == ("rust",)


def test_fence_with_longer_closing_and_inner_shorter_fence_lines() -> None:
    md = "````md\n```\ninner\n```\n````\n\n后文\n"
    plan, _ = run(md, parent_max=500, child_max=100, overlap=0)
    assert plan.parents[0].children[0].code_langs == ("md",)
    assert len(plan.parents[0].children) == 1


def test_unclosed_fence_extends_to_end() -> None:
    md = "前文\n\n```py\nx = 1\n\n\n仍是代码\n"
    plan, _ = run(md, 500, 100, 0)
    assert plan.parents[0].children[0].code_langs == ("py",)


def test_hash_inside_code_block_is_not_a_heading() -> None:
    # 代码块内的 "# comment" 不能触发标题单元划分：整块保持原子
    code = "```bash\n# comment one\necho hi\n# comment two\n```\n"
    md = "段落" + "字" * 20 + "\n\n" + code
    plan, _ = run(md, parent_max=500, child_max=100, overlap=0)
    cs = md.index("```bash")
    holders = [c for p in plan.parents for c in p.children if c.start <= cs and c.end >= len(md)]
    assert len(holders) == 1


def test_overlap_containing_code_tail_counts_toward_code_langs() -> None:
    # 前一个 Child 以代码块结尾，后一个 Child 的重叠落在该代码块内 -> 其 content 含该代码片段
    code = "```py\n" + "z" * 60 + "\n```\n"  # 70 字符
    md = code + "\n" + "后" * 60 + "\n"
    plan, _ = run(md, parent_max=1000, child_max=100, overlap=20)
    kids = plan.parents[0].children
    assert kids[0].code_langs == ("py",)
    assert kids[1].overlap_len > 0 and kids[1].code_langs == ("py",)
