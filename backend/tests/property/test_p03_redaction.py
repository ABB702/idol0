"""属性测试：输出脱敏（Property 3）。

**Validates: Requirements 2.12**
"""

from __future__ import annotations

import logging
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from app import logging_setup
from app.logging_setup import DailyFileHandler, RedactFilter, log_file_name, setup_logging
from app.redact import (
    MASK_PREFIX,
    get_known_api_keys,
    mask_api_key,
    redact_text,
    set_known_api_keys,
)

SETTINGS = settings(max_examples=100, deadline=None)

# ---------------------------------------------------------------- 策略

# 任意长度 ≥ 8、不含 '*'、非纯空白的 Key（纯空白会被登记函数忽略，不属于合法 Key）
_any_key = st.text(
    alphabet=st.characters(blacklist_characters="*", blacklist_categories=("Cs",)),
    min_size=8,
    max_size=40,
).filter(lambda k: k.strip() != "")

# 仅字母数字的 Key：不可能与日志行的时间戳 / 级别 / logger 名等固定部分巧合重合
_alnum_key = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=8, max_size=30
)

_plain_text = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=60)

_token_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._~+/=-"
_bearer_token = st.text(alphabet=_token_chars, min_size=5, max_size=40)


def _keys_with_overlap(key_strategy: st.SearchStrategy[str]) -> st.SearchStrategy[list[str]]:
    """Key 集合：独立 Key，并混入"某 Key 的子串 / 超串"，使 Key 互为子串。"""

    @st.composite
    def build(draw: st.DrawFn) -> list[str]:
        base = draw(st.lists(key_strategy, min_size=1, max_size=4))
        keys = list(base)
        for k in base:
            if draw(st.booleans()) and len(k) > 8:
                start = draw(st.integers(0, len(k) - 8))
                end = draw(st.integers(start + 8, len(k)))
                keys.append(k[start:end])  # 子串（长度仍 ≥ 8）
            if draw(st.booleans()):
                keys.append(draw(_plain_text.filter(lambda s: "*" not in s)) + k)  # 超串
        keys = [k for k in keys if len(k) >= 8 and k.strip() and "*" not in k]
        return draw(st.permutations(keys))

    return build()


@st.composite
def _text_with_keys(draw: st.DrawFn, key_strategy: st.SearchStrategy[str] = _any_key):
    """返回 (keys, text)：text 由随机文本与已知 Key（可多次、可相邻 / 重叠）拼接而成。"""
    keys = draw(_keys_with_overlap(key_strategy))
    pieces = draw(
        st.lists(st.one_of(_plain_text, st.sampled_from(keys)), min_size=1, max_size=8)
    )
    pieces.append(draw(st.sampled_from(keys)))  # 至少含一个 Key 明文
    pieces = draw(st.permutations(pieces))
    return keys, "".join(pieces)


@st.composite
def _text_with_keys_and_bearer(draw: st.DrawFn):
    """在 _text_with_keys 的基础上随机混入 ``Bearer <任意长度 token>``（含极短 token 与已掩码形式）。"""
    keys, text = draw(_text_with_keys())
    token = draw(
        st.one_of(
            st.text(alphabet=_token_chars + "*", min_size=1, max_size=20),
            st.sampled_from(["*", "****", "********", "************", MASK_PREFIX + "abcd"]),
        )
    )
    sep = draw(st.sampled_from([" ", "\t", "  "]))
    prefix = draw(st.sampled_from(["", "Authorization: ", " ", "\n"]))
    word = draw(st.sampled_from(["Bearer", "bearer", "BEARER"]))
    suffix = draw(st.sampled_from(["", " ", "\n"]))
    return keys, text + prefix + word + sep + token + suffix


# ---------------------------------------------------------------- 纯函数脱敏


# Feature: knowledge-agent-app, Property 3: 输出脱敏
@SETTINGS
@given(data=_text_with_keys())
def test_redact_removes_every_known_key(data: tuple[list[str], str]) -> None:
    """任意文本夹带任意已知 Key（互为子串、多次出现、被其他文本包围）后，脱敏结果不含任何 Key 明文。"""
    keys, text = data
    assume(any(k in text for k in keys))
    out = redact_text(text, keys)
    for k in keys:
        assert k not in out, f"Key 明文残留: {k!r} in {out!r}"
    # 登记到全局集合后（known_keys=None）结果一致
    previous = get_known_api_keys()
    set_known_api_keys(keys)
    try:
        assert redact_text(text) == out
    finally:
        set_known_api_keys(previous)


# Feature: knowledge-agent-app, Property 3: 输出脱敏
@SETTINGS
@given(
    data=_text_with_keys(),
    token=_bearer_token,
    word=st.sampled_from(["Bearer", "bearer", "BEARER"]),
    sep=st.sampled_from([" ", "\t", "   "]),
)
def test_redact_masks_bearer_token(data: tuple[list[str], str], token: str, word: str, sep: str) -> None:
    """``Bearer <token>`` 中的 token 被掩码（8 个 ``*`` + 末 4 位），关键字与分隔符保持。"""
    keys, filler = data
    assume("bearer" not in filler.lower())
    assume(not any(k in token or token in k for k in keys))
    redacted_filler = redact_text(filler, keys)
    assume(token not in redacted_filler)  # 避免填充文本本身巧合含 token
    line = f"{word}{sep}{token}"
    out = redact_text(f"{filler}\n{line} \n{filler}", keys)
    assert f"{word}{sep}{mask_api_key(token)} " in out
    assert out == f"{redacted_filler}\n{word}{sep}{mask_api_key(token)} \n{redacted_filler}"
    assert token not in out


# Feature: knowledge-agent-app, Property 3: 输出脱敏
@SETTINGS
@given(data=_text_with_keys_and_bearer())
def test_redact_is_idempotent(data: tuple[list[str], str]) -> None:
    """脱敏幂等：redact(redact(x)) == redact(x)，且二次脱敏后仍不含 Key 明文。"""
    keys, text = data
    once = redact_text(text, keys)
    twice = redact_text(once, keys)
    assert twice == once
    for k in keys:
        assert k not in twice


# Feature: knowledge-agent-app, Property 3: 输出脱敏
@SETTINGS
@given(text=_plain_text, keys=_keys_with_overlap(_any_key))
def test_text_without_key_is_unchanged(text: str, keys: list[str]) -> None:
    """不含任何已知 Key（且无 Bearer 凭据）的文本经脱敏后保持不变。"""
    assume(not any(k in text for k in keys))
    assume("bearer" not in text.lower())
    assert redact_text(text, keys) == text
    assert redact_text(text, []) == text


# ---------------------------------------------------------------- 经日志处理器写入文件


def _fixed_clock() -> datetime:
    return datetime(2025, 3, 4, 10, 20, 30, 123000, tzinfo=timezone.utc).astimezone()


def _emit_all(logger: logging.Logger, text: str, extra: str) -> None:
    logger.info(text)  # 消息本身含 Key
    logger.warning("prefix %s suffix", text)  # 通过 % 参数带入 Key
    logger.error("ctx %(v)s", {"v": extra})  # 字典参数
    try:
        raise RuntimeError(text)  # 异常堆栈文本含 Key
    except RuntimeError:
        logger.exception("failed")


def _read_log(directory: Path) -> str:
    path = directory / log_file_name(_fixed_clock().date())
    return path.read_bytes().decode("utf-8")


# Feature: knowledge-agent-app, Property 3: 输出脱敏
@SETTINGS
@given(data=_text_with_keys(_alnum_key))
def test_log_file_never_contains_key_plaintext(data: tuple[list[str], str]) -> None:
    """经 DailyFileHandler + RedactFilter 写入的日志文件（消息、参数、异常堆栈）不含任何 Key 明文。"""
    keys, text = data
    logger = logging.getLogger(f"p3.{uuid.uuid4().hex}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    with tempfile.TemporaryDirectory() as tmp:
        handler = DailyFileHandler(tmp, clock=_fixed_clock)
        handler.addFilter(RedactFilter(keys))
        logger.addHandler(handler)
        try:
            _emit_all(logger, text, text)
        finally:
            logger.removeHandler(handler)
            handler.close()
        content = _read_log(Path(tmp))
    assert content.strip(), "日志文件不应为空"
    for k in keys:
        assert k not in content, f"日志文件含 Key 明文: {k!r}"


# Feature: knowledge-agent-app, Property 3: 输出脱敏
@SETTINGS
@given(data=_text_with_keys(_alnum_key))
def test_setup_logging_wiring_redacts_registered_keys(data: tuple[list[str], str]) -> None:
    """通过 setup_logging 安装、使用全局登记的已知 Key（known_keys=None）时，日志文件同样不含明文。"""
    keys, text = data
    logger = logging.getLogger(f"p3w.{uuid.uuid4().hex}")
    logger.propagate = False
    previous_keys = get_known_api_keys()
    previous_installed = logging_setup._installed
    set_known_api_keys(keys)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            handler = setup_logging(tmp, clock=_fixed_clock, logger=logger)
            try:
                _emit_all(logger, text, text)
            finally:
                logger.removeHandler(handler)
                handler.close()
            content = _read_log(Path(tmp))
    finally:
        set_known_api_keys(previous_keys)
        logging_setup._installed = previous_installed
    for k in keys:
        assert k not in content, f"日志文件含 Key 明文: {k!r}"


# Feature: knowledge-agent-app, Property 3: 输出脱敏
@SETTINGS
@given(text=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ,.:!?", max_size=60), keys=st.lists(_alnum_key, max_size=3))
def test_log_message_without_key_is_preserved(text: str, keys: list[str]) -> None:
    """不含 Key 的日志消息原样写入文件。"""
    assume("bearer" not in text.lower())
    assume(not any(k in text for k in keys))
    assume("\n" not in text)
    logger = logging.getLogger(f"p3n.{uuid.uuid4().hex}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    with tempfile.TemporaryDirectory() as tmp:
        handler = DailyFileHandler(tmp, clock=_fixed_clock)
        handler.addFilter(RedactFilter(keys))
        logger.addHandler(handler)
        try:
            logger.info(text)
        finally:
            logger.removeHandler(handler)
            handler.close()
        content = _read_log(Path(tmp))
    assert content.endswith(f"[INFO] {logger.name}: {text}\n")
