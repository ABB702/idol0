"""评测统计纯函数 compute_stats 的单元测试。

**Validates: Requirements 17.12, 18.8**
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from app.agents.eval_parse import SCORE_FIELDS, EvaluationResult
from app.db.eval_repo import EvaluationRecord, compute_stats, window_start

TZ = timezone(timedelta(hours=8))
NOW = datetime(2025, 3, 10, 15, 30, tzinfo=TZ)


def _result(score: str) -> EvaluationResult:
    kwargs: dict[str, object] = {}
    for name in SCORE_FIELDS:
        kwargs[name] = Decimal(score)
        kwargs[f"{name}_reason"] = "理由"
    return EvaluationResult(**kwargs)  # type: ignore[arg-type]


def _rec(status: str, completed_at: datetime | None, score: str = "0.50") -> EvaluationRecord:
    return EvaluationRecord(
        id="i",
        message_id="m",
        status=status,
        query_text="q",
        context_text="",
        ground_truth="",
        result=_result(score) if status == "completed" else None,
        attempts=(),
        completed_at=completed_at,
        created_at=NOW,
    )


def test_empty_window_has_no_data() -> None:
    stats = compute_stats([], NOW, TZ)
    for w in (stats.last_7_days, stats.last_30_days):
        assert w.count == 0 and not w.has_data
        assert all(w.averages[name] is None for name in SCORE_FIELDS)


def test_only_completed_in_window_counted() -> None:
    records = [
        _rec("completed", NOW - timedelta(hours=1), "0.80"),
        _rec("completed", NOW - timedelta(days=2), "0.50"),
        _rec("failed", NOW - timedelta(hours=1)),
        _rec("running", None),
    ]
    stats = compute_stats(records, NOW, TZ)
    assert stats.last_7_days.count == 2
    assert stats.last_7_days.averages["correctness"] == Decimal("0.65")
    assert stats.last_30_days.count == 2


def test_window_boundaries_use_local_calendar_days() -> None:
    start7 = window_start(NOW, TZ, 7)
    assert start7 == datetime(2025, 3, 4, 0, 0, tzinfo=TZ)  # 今天往前共 7 个自然日
    records = [
        _rec("completed", start7, "1.00"),  # 恰在起点：计入
        _rec("completed", start7 - timedelta(seconds=1), "0.00"),  # 7 天窗口之外，30 天之内
        _rec("completed", NOW + timedelta(seconds=1), "0.00"),  # 晚于 now：不计入
        _rec("completed", NOW, "1.00"),  # 恰为 now：计入
        _rec("completed", window_start(NOW, TZ, 30) - timedelta(seconds=1), "0.00"),  # 30 天之外
    ]
    stats = compute_stats(records, NOW, TZ)
    assert (stats.last_7_days.count, stats.last_30_days.count) == (2, 3)
    assert stats.last_7_days.averages["relevance"] == Decimal("1.00")
    assert stats.last_30_days.averages["relevance"] == Decimal("0.67")


def test_utc_timestamps_are_converted_to_local_day() -> None:
    # UTC 2025-03-03 17:00 = 本地（+8）3 月 4 日 01:00，属于 7 天窗口
    in_window = _rec("completed", datetime(2025, 3, 3, 17, 0, tzinfo=timezone.utc))
    out_window = _rec("completed", datetime(2025, 3, 3, 15, 59, tzinfo=timezone.utc))  # 本地 3 月 3 日 23:59
    stats = compute_stats([in_window, out_window], NOW, TZ)
    assert stats.last_7_days.count == 1 and stats.last_30_days.count == 2


def test_mean_rounds_half_up() -> None:
    # (0.01 + 0.02) / 2 = 0.015 → 0.02
    records = [_rec("completed", NOW, "0.01"), _rec("completed", NOW, "0.02")]
    assert compute_stats(records, NOW, TZ).last_7_days.averages["correctness"] == Decimal("0.02")


def test_naive_now_rejected() -> None:
    with pytest.raises(ValueError):
        compute_stats([], datetime(2025, 3, 10), TZ)
