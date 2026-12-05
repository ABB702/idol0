"""属性测试：评测统计（Property 43）。

最近 7 / 30 天的各维度平均分与样本数仅由状态为 completed 且完成时间（本地时区）落在窗口内的记录决定，
与对这些记录直接求算术平均（两位小数，ROUND_HALF_UP）一致；失败 / 评测中 / 无完成时间的记录不计入；
窗口内无记录时各维度为 None（"暂无数据"）。

**Validates: Requirements 17.12, 18.8**
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone, tzinfo
from decimal import ROUND_HALF_UP, Decimal, localcontext
from random import Random
from typing import Optional

from hypothesis import given, settings
from hypothesis import strategies as st

from app.agents.eval_parse import SCORE_FIELDS, EvaluationResult
from app.db.eval_repo import EvaluationRecord, compute_stats

_TWO_PLACES = Decimal("0.01")

# 本地时区：含整点、半点与 45 分钟偏移的固定偏移时区
_tzs = st.sampled_from([-720, -330, -60, 0, 60, 330, 345, 480, 840]).map(
    lambda m: timezone(timedelta(minutes=m))
)
_now_utc = st.datetimes(min_value=datetime(2000, 1, 1), max_value=datetime(2100, 1, 1), timezones=st.just(timezone.utc))
_score = st.integers(min_value=0, max_value=100).map(lambda n: Decimal(n) / 100)


@st.composite
def _results(draw: st.DrawFn) -> EvaluationResult:
    kwargs: dict[str, object] = {}
    for name in SCORE_FIELDS:
        kwargs[name] = draw(_score)
        kwargs[f"{name}_reason"] = "理由"
    return EvaluationResult(**kwargs)  # type: ignore[arg-type]


@st.composite
def _record(draw: st.DrawFn, now: datetime, tz: tzinfo) -> EvaluationRecord:
    """状态 / 完成时间 / 分数任意的评测记录；完成时间重点落在窗口边界附近，且以任意时区表示。"""
    midnight = datetime.combine(now.astimezone(tz).date(), datetime.min.time(), tzinfo=tz)
    anchor = draw(st.sampled_from([now, midnight - timedelta(days=6), midnight - timedelta(days=29)]))
    near = anchor + timedelta(seconds=draw(st.integers(min_value=-2, max_value=2)))
    scattered = now + timedelta(seconds=draw(st.integers(min_value=-45 * 86400, max_value=2 * 86400)))
    when = draw(st.sampled_from([near, scattered])).astimezone(draw(_tzs))

    status = draw(st.sampled_from(["completed", "completed", "completed", "failed", "running"]))
    result = draw(_results()) if status == "completed" else None
    # 失败记录也带完成时间（评测已结束）；少量 completed 缺完成时间
    completed_at: Optional[datetime] = when if status != "running" or draw(st.booleans()) else None
    if status == "completed" and draw(st.integers(min_value=0, max_value=9)) == 0:
        completed_at = None
    return EvaluationRecord(
        id="i",
        message_id="m",
        status=status,
        query_text="q",
        context_text="",
        ground_truth="",
        result=result,
        attempts=(),
        completed_at=completed_at,
        created_at=now,
    )


@st.composite
def _scenario(draw: st.DrawFn) -> tuple[list[EvaluationRecord], datetime, tzinfo]:
    tz = draw(_tzs)
    now = draw(_now_utc).astimezone(tz)
    records = draw(st.lists(_record(now, tz), max_size=25))
    return records, now, tz


def _oracle_includes(rec: EvaluationRecord, now: datetime, tz: tzinfo, days: int) -> bool:
    """独立口径：完成时间的本地日期 ≥ 今天 − (days−1) 天，且不晚于 now。"""
    if rec.status != "completed" or rec.completed_at is None or rec.result is None:
        return False
    if rec.completed_at > now:
        return False
    first_day = now.astimezone(tz).date() - timedelta(days=days - 1)
    return rec.completed_at.astimezone(tz).date() >= first_day


def _oracle_mean(values: list[Decimal]) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 60
        return (sum(values, Decimal(0)) / len(values)).quantize(_TWO_PLACES, rounding=ROUND_HALF_UP)


@settings(max_examples=300, deadline=None)
@given(_scenario())
def test_stats_match_direct_average_over_window(scenario: tuple[list[EvaluationRecord], datetime, tzinfo]) -> None:
    records, now, tz = scenario
    stats = compute_stats(records, now, tz)

    for days, window in ((7, stats.last_7_days), (30, stats.last_30_days)):
        selected = [r for r in records if _oracle_includes(r, now, tz, days)]
        assert window.days == days
        assert window.count == len(selected)
        assert window.has_data == bool(selected)
        assert set(window.averages) == set(SCORE_FIELDS)
        for name in SCORE_FIELDS:
            if not selected:
                assert window.averages[name] is None
            else:
                assert window.averages[name] == _oracle_mean([getattr(r.result, name) for r in selected])


@settings(max_examples=200, deadline=None)
@given(_scenario(), st.randoms(use_true_random=False))
def test_stats_ignore_order_and_non_completed_records(
    scenario: tuple[list[EvaluationRecord], datetime, tzinfo], rnd: Random
) -> None:
    records, now, tz = scenario
    base = compute_stats(records, now, tz)

    shuffled = list(records)
    rnd.shuffle(shuffled)
    assert compute_stats(shuffled, now, tz) == base

    # 去掉失败 / 评测中的记录，结果不变
    assert compute_stats([r for r in records if r.status == "completed"], now, tz) == base

    # 30 天窗口样本数 ≥ 7 天窗口样本数
    assert base.last_30_days.count >= base.last_7_days.count
