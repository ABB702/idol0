"""属性 11：重叠只存在于同一 Parent 内的相邻 Child 之间。

**Validates: Requirements 7.4**
"""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from app.content.chunker import ChunkConfig, chunk_document
from tests.property.test_p09_chunk_coverage import _SETTINGS, configs, markdowns

# ---------------------------------------------------------------- 属性


@_SETTINGS
@given(md=markdowns, cfg=configs())
def test_overlap_only_between_adjacent_children_in_same_parent(
    md: str, cfg: ChunkConfig
) -> None:
    # Feature: knowledge-agent-app, Property 11: 重叠只存在于同一 Parent 内的相邻 Child 之间
    plan = chunk_document(md, cfg)

    for p in plan.parents:
        assert p.children
        first = p.children[0]

        # 每个 Parent 的首个 Child 不带重叠：不会含有上一个 Parent 的任何文本
        assert first.overlap_len == 0
        assert first.content == md[p.start : first.end]
        assert first.start == p.start

        prev = None
        for c in p.children:
            assert 0 <= c.overlap_len <= cfg.overlap

            # 重叠前缀对应的正文区间必须完全落在本 Parent 内（不跨 Parent）
            assert c.start - c.overlap_len >= p.start
            assert md[c.start - c.overlap_len : c.end] == c.content

            if prev is not None:
                # 重叠不超过前一个 Child 的自有文本，且等于其末尾同长度片段
                own_prev = prev.content[prev.overlap_len :]
                assert c.overlap_len <= len(own_prev)
                assert c.content[: c.overlap_len] == own_prev[len(own_prev) - c.overlap_len :]
                # 重叠区间紧邻前一个 Child 的结束位置
                assert c.start - c.overlap_len >= prev.start
                assert md[c.start - c.overlap_len : c.start] == c.content[: c.overlap_len]
                # 自有文本首尾相接
                assert c.start == prev.end
            prev = c

    # 不同 Parent 的 Child 之间不存在重叠：相邻 Parent 之间无缝衔接，
    # 且后一个 Parent 的首个 Child 不以前一个 Parent 的末尾文本开头（由 overlap_len == 0 保证）
    for a, b in zip(plan.parents, plan.parents[1:]):
        assert a.end == b.start
        assert b.children[0].overlap_len == 0
        assert b.children[0].content == b.content[: len(b.children[0].content)]

    # 结构化自检接口与上述独立断言一致
    assert (
        plan.check_invariants(
            md, parent_max=cfg.parent_max, child_max=cfg.child_max, overlap=cfg.overlap
        )
        == []
    )


@_SETTINGS
@given(md=markdowns, data=st.data())
def test_zero_overlap_config_yields_no_overlap(md: str, data: st.DataObject) -> None:
    # Feature: knowledge-agent-app, Property 11: 重叠只存在于同一 Parent 内的相邻 Child 之间
    parent_max = data.draw(st.integers(min_value=500, max_value=8000))
    child_max = data.draw(st.integers(min_value=100, max_value=min(2000, parent_max - 1)))
    cfg = ChunkConfig(parent_max=parent_max, child_max=child_max, overlap=0)

    plan = chunk_document(md, cfg)
    for p in plan.parents:
        for c in p.children:
            assert c.overlap_len == 0
            assert c.content == md[c.start : c.end]


@_SETTINGS
@given(md=markdowns)
def test_overlap_with_default_config(md: str) -> None:
    # Feature: knowledge-agent-app, Property 11: 重叠只存在于同一 Parent 内的相邻 Child 之间
    cfg = ChunkConfig()
    plan = chunk_document(md)
    for p in plan.parents:
        assert p.children[0].overlap_len == 0
        for prev, c in zip(p.children, p.children[1:]):
            own_prev = prev.content[prev.overlap_len :]
            assert c.overlap_len <= min(cfg.overlap, len(own_prev))
            assert c.content[: c.overlap_len] == own_prev[len(own_prev) - c.overlap_len :]
