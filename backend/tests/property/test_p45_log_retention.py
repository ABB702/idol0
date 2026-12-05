"""属性测试：日志与执行轨迹保留（Property 45）。

**Validates: Requirements 19.3, 20.2**

本文件只覆盖日志部分（``prune_logs``）。执行轨迹 14 天清理（任务 3.5 的
``purge_older_than``）实现后，应复用下面的纯函数 ``is_expired`` / ``kept_window`` 断言同一日期规则。
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path, PurePosixPath, PureWindowsPath

from hypothesis import example, given, settings
from hypothesis import strategies as st

from app.logging_setup import LOG_RETENTION_DAYS, log_file_name, prune_logs

# ---------------------------------------------------------------------------
# 可复用的日期规则（与被测实现独立，用"相差天数"表述，而非 cutoff 比较）
# ---------------------------------------------------------------------------


def is_expired(day: date, today: date, days: int = LOG_RETENTION_DAYS) -> bool:
    """day 早于 today−(days−1)，即与 today 相差 ≥ days 天，应被清理。"""
    return (today - day).days >= days


def in_kept_window(day: date, today: date, days: int = LOG_RETENTION_DAYS) -> bool:
    """day 属于含当日在内最近 days 个自然日：today−(days−1) ≤ day ≤ today。"""
    return 0 <= (today - day).days <= days - 1


def kept_window(today: date, days: int = LOG_RETENTION_DAYS) -> set[date]:
    """最近 days 个自然日（含 today）的日期集合。"""
    return {today - timedelta(days=i) for i in range(days)}


# ---------------------------------------------------------------------------
# 生成器
# ---------------------------------------------------------------------------

_dates = st.dates(min_value=date(1900, 1, 1), max_value=date(2200, 12, 31))

# 跨月 / 跨年 / 闰年边界附近的 today
_BOUNDARY_TODAYS = [
    date(2024, 3, 1),  # 闰年 2 月之后
    date(2023, 3, 1),  # 平年 2 月之后
    date(2024, 1, 1),  # 跨年
    date(2024, 1, 13),  # 窗口刚好回到上一年 12-31
    date(2024, 2, 29),  # 闰日
    date(2000, 3, 14),  # 400 年闰年
    date(1900, 3, 14),  # 非闰世纪年
]


@st.composite
def _today_and_dates(draw):
    """today 及围绕其 ±40 天（覆盖保留窗口两侧与未来）的日期集合。"""
    today = draw(st.one_of(_dates, st.sampled_from(_BOUNDARY_TODAYS)))
    offsets = draw(st.lists(st.integers(min_value=-40, max_value=40), max_size=40))
    far = draw(st.lists(_dates, max_size=5))
    days = [today + timedelta(days=o) for o in offsets] + far
    return today, days


_INVALID_NAMES = st.sampled_from(
    [
        "backend.log",
        "backend-2024-01-01.txt",
        "backend-2024-01-01.log.1",
        "backend-2024-01-01.log.gz",
        "Backend-2024-01-01.log",
        "backend-2024-1-1.log",
        "backend-24-01-01.log",
        "backend-2024-02-30.log",  # 日期非法
        "backend-2023-02-29.log",  # 平年无 2/29
        "backend-1900-02-29.log",  # 世纪年非闰
        "backend-2024-13-01.log",
        "backend-2024-00-10.log",
        "backend-0000-01-01.log",
        "backend-２０２０-01-01.log",  # 全角数字
        "xbackend-2000-01-01.log",
        "backend-2000-01-01.log ",
        "readme.md",
        "",
    ]
)


def _wrap(names: list[str], kind: str):
    """按 kind 把文件名转成 str / Path / 带目录的 str。"""
    if kind == "str":
        return list(names)
    if kind == "dir_str":
        return [f"logs/{n}" for n in names]
    if kind == "path":
        return [Path("logs") / n for n in names]
    if kind == "posix":
        return [PurePosixPath("/var/log/app") / n for n in names]
    return [PureWindowsPath("C:/logs") / n for n in names]


_kinds = st.sampled_from(["str", "dir_str", "path", "posix", "windows"])


def _name_of(f) -> str:
    return str(f).replace("\\", "/").rsplit("/", 1)[-1]


# ---------------------------------------------------------------------------
# 属性
# ---------------------------------------------------------------------------


# Feature: knowledge-agent-app, Property 45: 日志与执行轨迹保留
@settings(max_examples=200, deadline=None)
@given(data=_today_and_dates(), kind=_kinds)
@example(data=(date(2024, 1, 13), [date(2023, 12, 30), date(2023, 12, 31), date(2024, 1, 1)]), kind="str")
@example(data=(date(2024, 3, 1), [date(2024, 2, 16), date(2024, 2, 17), date(2024, 2, 29)]), kind="str")
@example(data=(date(2023, 3, 1), [date(2023, 2, 15), date(2023, 2, 16), date(2023, 2, 28)]), kind="str")
def test_prune_deletes_exactly_files_older_than_window(data, kind):
    """被删集合恰为日期早于 today−13 天的合法命名文件；保留集合恰为最近 14 个自然日内的文件。"""
    today, days = data
    unique_days = sorted(set(days))
    names = [log_file_name(d) for d in unique_days]
    files = _wrap(names, kind)

    doomed = prune_logs(files, today)

    expected = [f for f, d in zip(files, unique_days) if is_expired(d, today)]
    assert doomed == expected

    doomed_ids = {id(f) for f in doomed}
    kept = [(f, d) for f, d in zip(files, unique_days) if id(f) not in doomed_ids]
    window = kept_window(today)
    # 窗口内的日期全部保留（且窗口日期恰为 14 个）
    assert len(window) == LOG_RETENTION_DAYS
    assert {d for _, d in kept if d <= today} == {d for d in unique_days if d in window}
    for _, d in kept:
        assert d > today or in_kept_window(d, today)
    for f in doomed:
        d = unique_days[files.index(f)]
        assert d < min(window)


# Feature: knowledge-agent-app, Property 45: 日志与执行轨迹保留
@settings(max_examples=200, deadline=None)
@given(
    data=_today_and_dates(),
    bad=st.lists(_INVALID_NAMES, max_size=10),
    kind=_kinds,
    seed=st.randoms(use_true_random=False),
)
def test_prune_never_deletes_invalid_names_or_future_files(data, bad, kind, seed):
    """不合法命名与未来日期文件不被删除；输入顺序与类型保持。"""
    today, days = data
    valid = [log_file_name(d) for d in days]
    future = [log_file_name(today + timedelta(days=n)) for n in (1, 2, 30)] if today < date(2200, 1, 1) else []
    names = valid + list(bad) + future
    seed.shuffle(names)
    files = _wrap(names, kind)

    doomed = prune_logs(files, today)

    # 被删文件都是合法命名且已过期
    from app.logging_setup import parse_log_date

    for f in doomed:
        d = parse_log_date(f)
        assert d is not None and is_expired(d, today)
    # 不合法命名、未来日期、窗口内文件一个都不在被删集合中
    for f in files:
        d = parse_log_date(f)
        if d is None or d > today or in_kept_window(d, today):
            assert not any(f is x for x in doomed)
    # 顺序与输入一致（输入的子序列），元素类型与原对象一致
    it = iter(files)
    assert all(any(x is y for y in it) for x in doomed)
    assert all(type(x) is type(files[0]) for x in doomed)
    # 与"独立计算"的期望完全一致
    expected = [
        f for f in files if (d := parse_log_date(f)) is not None and (today - d).days >= LOG_RETENTION_DAYS
    ]
    assert doomed == expected


# Feature: knowledge-agent-app, Property 45: 日志与执行轨迹保留
@settings(max_examples=100, deadline=None)
@given(today=st.one_of(_dates, st.sampled_from(_BOUNDARY_TODAYS)))
def test_window_boundary_is_exactly_14_days(today):
    """today−13 保留、today−14 删除；today 与未来日保留；重复文件名各自独立判断且不修改输入。"""
    keep_edge = log_file_name(today - timedelta(days=LOG_RETENTION_DAYS - 1))
    drop_edge = log_file_name(today - timedelta(days=LOG_RETENTION_DAYS))
    files = [keep_edge, drop_edge, log_file_name(today), log_file_name(today + timedelta(days=1)), drop_edge]
    snapshot = list(files)

    assert prune_logs(files, today) == [drop_edge, drop_edge]
    assert files == snapshot
    assert prune_logs([], today) == []


# Feature: knowledge-agent-app, Property 45: 日志与执行轨迹保留
@settings(max_examples=100, deadline=None)
@given(today=st.one_of(_dates, st.sampled_from(_BOUNDARY_TODAYS)), days=st.integers(min_value=1, max_value=60))
def test_retention_days_parameter_follows_same_rule(today, days):
    """自定义保留天数 N 时，同一规则：保留最近 N 个自然日（含当日），其余删除。"""
    offsets = range(-5, days + 5)
    ds = [today - timedelta(days=o) for o in offsets]
    files = [log_file_name(d) for d in ds]

    doomed = prune_logs(files, today, days)

    assert doomed == [f for f, d in zip(files, ds) if is_expired(d, today, days)]
    kept_days = {d for f, d in zip(files, ds) if f not in doomed and d <= today}
    assert kept_days == kept_window(today, days)
