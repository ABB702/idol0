"""Update_Scheduler 纯判定函数的单元测试（需求 13.1–13.6、13.9、13.10、21.13）。"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import pytest

from app.update.scheduler import (
    DecisionReason,
    ManualRejection,
    Snapshot,
    TriggerSource,
    decide,
    decide_manual,
    parse_schedule_time,
)

TZ = timezone(timedelta(hours=8))
NOON = datetime(2025, 3, 10, 12, 0, tzinfo=TZ)


def snap(**kw) -> Snapshot:
    base = dict(
        now=NOON,
        initial_done=True,
        initial_running=False,
        task_running=False,
        embedding_ready=True,
        daily_done_today=False,
        schedule_time=time(9, 0),
        startup_check_pending=True,
        schedule_check_pending=False,
        schedule_armed_date=NOON.date(),
    )
    base.update(kw)
    return Snapshot(**base)


def test_startup_triggers_when_everything_ready() -> None:
    d = decide(snap())
    assert d.trigger is TriggerSource.STARTUP
    assert d.reason is DecisionReason.TRIGGERED
    assert not d.startup_check_pending and not d.schedule_check_pending


def test_already_done_today_clears_flags_without_trigger() -> None:
    d = decide(snap(daily_done_today=True))
    assert d.trigger is None and d.reason is DecisionReason.ALREADY_DONE_TODAY
    assert not d.startup_check_pending


def test_initial_not_done_clears_flags_unless_initial_running() -> None:
    d = decide(snap(initial_done=False))
    assert d.trigger is None and d.reason is DecisionReason.INITIAL_NOT_DONE
    assert not d.startup_check_pending

    d = decide(snap(initial_done=False, initial_running=True, task_running=True))
    assert d.trigger is None and d.reason is DecisionReason.DEFERRED_TASK_RUNNING
    assert d.startup_check_pending


@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"task_running": True}, DecisionReason.DEFERRED_TASK_RUNNING),
        ({"embedding_ready": False}, DecisionReason.DEFERRED_EMBEDDING_NOT_READY),
    ],
)
def test_deferred_keeps_flag(kw, reason) -> None:
    d = decide(snap(**kw))
    assert d.trigger is None and d.reason is reason
    assert d.startup_check_pending


def test_schedule_flag_armed_once_per_day_at_schedule_time() -> None:
    early = NOON.replace(hour=8, minute=59)
    d = decide(snap(now=early, startup_check_pending=False, schedule_armed_date=None))
    assert d.reason is DecisionReason.NO_PENDING and not d.schedule_check_pending

    at = NOON.replace(hour=9, minute=0)
    d = decide(snap(now=at, startup_check_pending=False, schedule_armed_date=None, embedding_ready=False))
    assert d.reason is DecisionReason.DEFERRED_EMBEDDING_NOT_READY
    assert d.schedule_check_pending and d.schedule_armed_date == at.date()

    # 同一天内标志被清除后不会再次置位
    d = decide(snap(now=at + timedelta(hours=1), startup_check_pending=False, schedule_armed_date=at.date()))
    assert d.reason is DecisionReason.NO_PENDING


def test_schedule_flag_reset_on_day_change() -> None:
    yesterday = date(2025, 3, 9)
    morning = NOON.replace(hour=7)
    d = decide(
        snap(
            now=morning,
            startup_check_pending=False,
            schedule_check_pending=True,
            schedule_armed_date=yesterday,
        )
    )
    assert d.reason is DecisionReason.NO_PENDING
    assert not d.schedule_check_pending and d.schedule_armed_date == yesterday


def test_trigger_source_schedule_when_no_startup_flag() -> None:
    d = decide(snap(startup_check_pending=False, schedule_check_pending=True))
    assert d.trigger is TriggerSource.SCHEDULE


def test_manual_rejection_codes_and_priority() -> None:
    assert decide_manual(snap()).allowed
    assert decide_manual(snap(task_running=True)).rejection is ManualRejection.TASK_RUNNING
    assert (
        decide_manual(snap(initial_running=True, task_running=True, initial_done=False)).rejection
        is ManualRejection.TASK_RUNNING
    )
    done_at = NOON - timedelta(hours=1)
    m = decide_manual(snap(daily_done_today=True, daily_done_at=done_at))
    assert m.rejection is ManualRejection.ALREADY_DONE_TODAY and m.completed_at == done_at
    assert decide_manual(snap(initial_done=False)).rejection is ManualRejection.INITIAL_NOT_DONE
    assert decide_manual(snap(embedding_ready=False)).rejection is ManualRejection.EMBEDDING_NOT_READY


@pytest.mark.parametrize("text", ["00:00", "09:00", "23:59"])
def test_parse_schedule_time_ok(text: str) -> None:
    assert parse_schedule_time(text).strftime("%H:%M") == text


@pytest.mark.parametrize("text", ["24:00", "9:00", "12:60", "abc", ""])
def test_parse_schedule_time_rejects(text: str) -> None:
    with pytest.raises(ValueError):
        parse_schedule_time(text)
