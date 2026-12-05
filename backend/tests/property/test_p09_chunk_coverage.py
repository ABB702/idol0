"""属性 9：切分覆盖性、顺序号与长度上限。

**Validates: Requirements 7.1, 7.3, 7.8, 7.9**
"""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.content.chunker import ChunkConfig, chunk_document

# ---------------------------------------------------------------- 策略

# 合法配置：Parent 500–8000、Child 100–2000、overlap 0–child_max//2、child_max < parent_max
@st.composite
def configs(draw: st.DrawFn) -> ChunkConfig:
    parent_max = draw(st.integers(min_value=500, max_value=8000))
    child_max = draw(st.integers(min_value=100, max_value=min(2000, parent_max - 1)))
    overlap = draw(st.integers(min_value=0, max_value=child_max // 2))
    return ChunkConfig(parent_max=parent_max, child_max=child_max, overlap=overlap)


_cjk = st.text(alphabet="我们的知识库问答系统切分测试内容，。！？、", min_size=1, max_size=120)
_latin = st.text(alphabet="abcdefg hij.klm!no? pqr,stu\t", min_size=1, max_size=200)
_sentence_text = st.one_of(_cjk, _latin)
_langs = st.sampled_from(["", "python", "js", "sql", " bash", "json title=x"])
_fences = st.sampled_from(["```", "~~~", "````"])


@st.composite
def code_blocks(draw: st.DrawFn) -> str:
    fence = draw(_fences)
    lang = draw(_langs)
    body_lines = draw(
        st.lists(st.text(alphabet="abc xyz_(){}=;#\t", max_size=150), min_size=0, max_size=25)
    )
    closed = draw(st.booleans()) if draw(st.integers(0, 9)) == 0 else True
    text = f"{fence}{lang}\n" + "\n".join(body_lines) + ("\n" if body_lines else "")
    return text + (fence + "\n" if closed else "")


_headings = st.builds(lambda n, t: "#" * n + " " + t + "\n", st.integers(1, 6), st.text(alphabet="标题abc ", min_size=1, max_size=30))
_paragraphs = _sentence_text.map(lambda t: t + "\n")
_lists = st.lists(_sentence_text.map(lambda t: "- " + t[:60]), min_size=1, max_size=12).map(lambda xs: "\n".join(xs) + "\n")
_tables = st.lists(st.text(alphabet="ab|c -", min_size=1, max_size=40), min_size=1, max_size=8).map(
    lambda xs: "\n".join("|" + x + "|" for x in xs) + "\n"
)
_blanks = st.integers(1, 3).map(lambda n: "\n" * n)

_block = st.one_of(_headings, _paragraphs, _lists, _tables, code_blocks(), _blanks)

# 结构化 Markdown：块之间随机插入空行
structured_md = st.lists(_block, min_size=0, max_size=40).map(
    lambda bs: "".join(b if b.endswith("\n\n") else b + "\n" for b in bs)
)
# 任意文本：覆盖含围栏字符 / 换行 / CRLF / 无断点长串的情况
free_md = st.text(alphabet="ab 。！？.!?\n\r`~#-|字\t", max_size=3000)
long_run_md = st.text(alphabet="字a", min_size=0, max_size=4000)  # 无任何断点，迫使硬切

markdowns = st.one_of(structured_md, free_md, long_run_md)

_SETTINGS = settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


# ---------------------------------------------------------------- 属性


@_SETTINGS
@given(md=markdowns, cfg=configs())
def test_chunk_coverage_order_and_length_bounds(md: str, cfg: ChunkConfig) -> None:
    # Feature: knowledge-agent-app, Property 9: 切分覆盖性、顺序号与长度上限
    plan = chunk_document(md, cfg)
    parents = plan.parents

    # 7.1：Parent 按顺序号拼接与正文逐字符相同；Parent 顺序号从 1 连续递增
    assert [p.seq for p in parents] == list(range(1, len(parents) + 1))
    assert "".join(p.content for p in parents) == md
    if md:
        assert parents, "非空正文至少产生一个 Parent"
    else:
        assert parents == ()

    for p in parents:
        # 7.9：Parent 长度不超过 parent_max（按码点计）
        assert 0 < len(p.content) <= cfg.parent_max

        # 7.3：Child 顺序号在 Parent 内从 1 连续递增，且至少有一个 Child
        assert p.children, "每个 Parent 至少有一个 Child"
        assert [c.seq for c in p.children] == list(range(1, len(p.children) + 1))

        # 7.3：去除各自 overlap_len 前缀后拼接，与 Parent 逐字符相同
        assert "".join(c.content[c.overlap_len :] for c in p.children) == p.content

        for c in p.children:
            # 7.8：Child（含重叠）长度不超过 child_max
            assert 0 <= c.overlap_len <= cfg.overlap
            assert len(c.content) <= cfg.child_max
            assert len(c.content) > c.overlap_len, "Child 必须有自有文本"
        assert p.children[0].overlap_len == 0

    # 结构化自检接口与上述独立断言一致
    assert (
        plan.check_invariants(
            md, parent_max=cfg.parent_max, child_max=cfg.child_max, overlap=cfg.overlap
        )
        == []
    )


@_SETTINGS
@given(md=markdowns)
def test_chunk_coverage_with_default_config(md: str) -> None:
    # Feature: knowledge-agent-app, Property 9: 切分覆盖性、顺序号与长度上限
    cfg = ChunkConfig()
    plan = chunk_document(md)  # 缺省配置
    assert plan.full_text() == md
    assert [p.seq for p in plan.parents] == list(range(1, len(plan.parents) + 1))
    for p in plan.parents:
        assert len(p.content) <= cfg.parent_max
        assert [c.seq for c in p.children] == list(range(1, len(p.children) + 1))
        assert "".join(c.content[c.overlap_len :] for c in p.children) == p.content
        assert all(len(c.content) <= cfg.child_max for c in p.children)
