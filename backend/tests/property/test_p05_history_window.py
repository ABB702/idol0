"""属性测试：对话历史窗口（设计 Property 5）。

**Validates: Requirements 3.4, 4.1**

预言函数不复用被测代码的排序/配对逻辑：期望结果直接由生成时的“轮次结构”
（按构造顺序记录的轮次与回复状态）得出，消息列表仅在最后被随机打乱。
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.agents.history import HistoryMessage, Turn, build_history

STATUSES = ["completed", "interrupted", "failed", "generating"]
ELIGIBLE = {"completed", "interrupted"}


@dataclass
class Scenario:
    messages: list[HistoryMessage]  # 已随机打乱
    expected_all: list[Turn]  # 全部合格轮次，按先后顺序


@st.composite
def scenarios(draw) -> Scenario:
    n_turns = draw(st.integers(min_value=0, max_value=30))
    # 每个轮次：0~2 条回复的状态序列（0 条 = 无回复的用户消息，不构成一轮）
    reply_statuses = draw(
        st.lists(
            st.lists(st.sampled_from(STATUSES), min_size=0, max_size=2),
            min_size=n_turns,
            max_size=n_turns,
        )
    )
    # seq 任意不连续递增：每条消息的步长 1~5
    steps = st.integers(min_value=1, max_value=5)
    start = draw(st.integers(min_value=0, max_value=1000))

    seq = start
    messages: list[HistoryMessage] = []
    expected: list[Turn] = []
    for i, statuses in enumerate(reply_statuses):
        seq += draw(steps)
        uid = f"u{i}"
        user_text = f"问题{i}"
        messages.append(HistoryMessage(uid, seq, "user", user_text))
        last_eligible_text: str | None = None
        for j, st_ in enumerate(statuses):
            seq += draw(steps)
            text = f"回答{i}-{j}"
            messages.append(
                HistoryMessage(f"a{i}-{j}", seq, "assistant", text, reply_to=uid, status=st_)
            )
            if st_ in ELIGIBLE:
                last_eligible_text = text  # 同一用户消息取 seq 最大者 = 构造顺序最后一条
        if last_eligible_text is not None:
            expected.append(Turn(user_text, last_eligible_text))

    shuffled = draw(st.permutations(messages))
    return Scenario(list(shuffled), expected)


# Feature: knowledge-agent-app, Property 5: 对话历史窗口
@settings(max_examples=200, deadline=None)
@given(sc=scenarios())
def test_history_window_default(sc: Scenario) -> None:
    snapshot = list(sc.messages)
    result = build_history(sc.messages)

    # 轮数 == min(合格轮数, 10)；取最后若干轮且保持先后顺序；不足 10 轮用全部
    assert len(result) == min(len(sc.expected_all), 10)
    assert result == sc.expected_all[-10:]
    if len(sc.expected_all) <= 10:
        assert result == sc.expected_all

    # 入参不被修改
    assert sc.messages == snapshot


# Feature: knowledge-agent-app, Property 5: 对话历史窗口
@settings(max_examples=200, deadline=None)
@given(sc=scenarios(), data=st.data())
def test_history_input_order_irrelevant(sc: Scenario, data: st.DataObject) -> None:
    other = data.draw(st.permutations(sc.messages))
    assert build_history(sc.messages) == build_history(list(other))
    assert build_history(iter(other)) == sc.expected_all[-10:]


# Feature: knowledge-agent-app, Property 5: 对话历史窗口
@settings(max_examples=200, deadline=None)
@given(sc=scenarios(), max_turns=st.integers(min_value=0, max_value=40))
def test_history_custom_max_turns(sc: Scenario, max_turns: int) -> None:
    result = build_history(sc.messages, max_turns)
    assert len(result) == min(len(sc.expected_all), max_turns)
    assert result == (sc.expected_all[-max_turns:] if max_turns > 0 else [])


# Feature: knowledge-agent-app, Property 5: 对话历史窗口
@settings(max_examples=100, deadline=None)
@given(sc=scenarios(), max_turns=st.integers(min_value=-50, max_value=-1))
def test_history_negative_max_turns_raises(sc: Scenario, max_turns: int) -> None:
    with pytest.raises(ValueError):
        build_history(sc.messages, max_turns)


# Feature: knowledge-agent-app, Property 5: 对话历史窗口
@settings(max_examples=100, deadline=None)
@given(
    n_ok=st.integers(min_value=0, max_value=25),
    bad_tail=st.lists(st.sampled_from(["failed", "generating"]), min_size=0, max_size=15),
    bad_interleave=st.booleans(),
)
def test_failed_and_generating_turns_do_not_take_slots(
    n_ok: int, bad_tail: list[str], bad_interleave: bool
) -> None:
    """失败/生成中的轮次不占 10 轮名额：合格轮次数不变则结果不变。"""
    messages: list[HistoryMessage] = []
    expected: list[Turn] = []
    seq = 0

    def add_turn(tag: str, status: str) -> None:
        nonlocal seq
        seq += 2
        messages.append(HistoryMessage(f"u{tag}", seq - 1, "user", f"问{tag}"))
        messages.append(
            HistoryMessage(f"a{tag}", seq, "assistant", f"答{tag}", reply_to=f"u{tag}", status=status)
        )
        if status in ELIGIBLE:
            expected.append(Turn(f"问{tag}", f"答{tag}"))

    for k in range(n_ok):
        add_turn(f"ok{k}", "completed" if k % 2 == 0 else "interrupted")
        if bad_interleave and k < len(bad_tail):
            add_turn(f"bad{k}", bad_tail[k])
    start = len(bad_tail) if bad_interleave else 0
    for k, s in enumerate(bad_tail[start:] if bad_interleave else bad_tail):
        add_turn(f"tail{k}", s)

    result = build_history(messages)
    assert result == expected[-10:]
    assert all(t.user.startswith("问ok") for t in result)
