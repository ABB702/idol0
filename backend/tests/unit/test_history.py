"""会话历史窗口单元测试（需求 3.4、4.1）。"""

from __future__ import annotations

import pytest

from app.agents.history import HistoryMessage, Turn, build_history


def _conv(statuses: list[str]) -> list[HistoryMessage]:
    """生成 len(statuses) 轮对话，第 i 轮回复状态为 statuses[i]。"""
    msgs: list[HistoryMessage] = []
    seq = 1
    for i, st in enumerate(statuses):
        msgs.append(HistoryMessage(f"u{i}", seq, "user", f"q{i}"))
        msgs.append(HistoryMessage(f"a{i}", seq + 1, "assistant", f"r{i}", f"u{i}", st))  # type: ignore[arg-type]
        seq += 2
    return msgs


def test_empty() -> None:
    assert build_history([]) == []


def test_fewer_than_max_uses_all() -> None:
    assert build_history(_conv(["completed"] * 3)) == [Turn(f"q{i}", f"r{i}") for i in range(3)]


def test_more_than_max_takes_latest_ten_in_order() -> None:
    result = build_history(_conv(["completed"] * 15))
    assert result == [Turn(f"q{i}", f"r{i}") for i in range(5, 15)]


def test_failed_and_generating_turns_excluded() -> None:
    msgs = _conv(["completed", "failed", "interrupted", "generating", "completed"])
    assert build_history(msgs) == [Turn("q0", "r0"), Turn("q2", "r2"), Turn("q4", "r4")]


def test_window_counts_only_included_turns() -> None:
    msgs = _conv(["failed"] + ["completed"] * 10)
    assert build_history(msgs) == [Turn(f"q{i}", f"r{i}") for i in range(1, 11)]


def test_unanswered_trailing_user_message_excluded() -> None:
    msgs = _conv(["completed"]) + [HistoryMessage("u9", 99, "user", "current")]
    assert build_history(msgs) == [Turn("q0", "r0")]


def test_sorted_by_seq_regardless_of_input_order() -> None:
    msgs = list(reversed(_conv(["completed"] * 3)))
    assert build_history(msgs) == [Turn(f"q{i}", f"r{i}") for i in range(3)]


def test_retry_reply_after_later_turn_keeps_user_order() -> None:
    # u0 的失败回复被重试，新回复 seq 大于第 1 轮
    msgs = _conv(["completed"])
    msgs += [
        HistoryMessage("u1", 3, "user", "q1"),
        HistoryMessage("a1", 4, "assistant", "r1", "u1", "completed"),
        HistoryMessage("a0b", 5, "assistant", "r0-retry", "u0", "completed"),
    ]
    # 同一用户消息有两条合格回复时取 seq 最大者
    assert build_history(msgs) == [Turn("q0", "r0-retry"), Turn("q1", "r1")]


def test_custom_max_turns() -> None:
    assert build_history(_conv(["completed"] * 4), max_turns=2) == [Turn("q2", "r2"), Turn("q3", "r3")]
    assert build_history(_conv(["completed"] * 4), max_turns=0) == []
    with pytest.raises(ValueError):
        build_history([], max_turns=-1)
