"""丢弃台账的纯逻辑单元测试（失败步骤映射、12 类计数）。

**Validates: Requirements 19.2, 14.12, 22.12**
"""
from __future__ import annotations

import pytest

from app.update.discard import (
    DISCARD_CATEGORIES,
    STEP_CATEGORY,
    FailureStep,
    category_for_step,
    count_by_category,
)


def test_twelve_distinct_categories() -> None:
    assert len(DISCARD_CATEGORIES) == 12 == len(set(DISCARD_CATEGORIES))
    assert "robots 禁止" not in DISCARD_CATEGORIES


@pytest.mark.parametrize(
    ("step", "category"),
    [
        (FailureStep.FETCH, "抓取失败"),
        (FailureStep.PARSE, "解析失败"),
        (FailureStep.CLEAN, "解析失败"),
        (FailureStep.FILTER, "过滤失败"),
        (FailureStep.CLASSIFY, "过滤失败"),
        (FailureStep.CHUNK, "入库失败"),
        (FailureStep.EMBED, "入库失败"),
        (FailureStep.INGEST, "入库失败"),
    ],
)
def test_step_mapping(step: FailureStep, category: str) -> None:
    assert category_for_step(step) == category
    assert set(STEP_CATEGORY) == set(FailureStep)
    assert set(STEP_CATEGORY.values()) <= set(DISCARD_CATEGORIES)


def test_count_by_category_zero_filled_and_rejects_unknown() -> None:
    counts = count_by_category(["重复", "重复", "抓取失败"])
    assert list(counts) == list(DISCARD_CATEGORIES)
    assert counts["重复"] == 2 and counts["抓取失败"] == 1 and sum(counts.values()) == 3
    with pytest.raises(ValueError):
        count_by_category(["robots 禁止"])
