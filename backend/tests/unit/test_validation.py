"""消息与标题校验的单元测试（需求 3.5、3.10）。"""

from __future__ import annotations

import pytest

from app.agents.validation import (
    MESSAGE_MAX_LENGTH,
    TITLE_MAX_LENGTH,
    ContentValidationError,
    validate_message,
    validate_title,
)


@pytest.mark.parametrize("value", ["", " ", "\n\t \u3000\u00a0"])
def test_message_blank_is_empty(value: str) -> None:
    with pytest.raises(ContentValidationError) as exc:
        validate_message(value)
    assert exc.value.reason == "empty"
    assert exc.value.field == "message"


def test_message_boundaries() -> None:
    assert validate_message("a") == "a"
    assert validate_message("a" * MESSAGE_MAX_LENGTH) == "a" * MESSAGE_MAX_LENGTH
    with pytest.raises(ContentValidationError) as exc:
        validate_message("a" * (MESSAGE_MAX_LENGTH + 1))
    assert exc.value.reason == "too_long"
    assert exc.value.length == MESSAGE_MAX_LENGTH + 1
    assert exc.value.max_length == MESSAGE_MAX_LENGTH


def test_message_is_stripped_before_length_check_and_returned_stripped() -> None:
    padded = "  \n" + "a" * MESSAGE_MAX_LENGTH + "\t \u3000"
    assert validate_message(padded) == "a" * MESSAGE_MAX_LENGTH


def test_message_keeps_inner_whitespace() -> None:
    assert validate_message("  a \n b  ") == "a \n b"


def test_length_counts_code_points_not_utf16_units() -> None:
    # 😀 是单个码点（UTF-16 下为 2 个码元），应计 1
    assert validate_message("😀" * MESSAGE_MAX_LENGTH) == "😀" * MESSAGE_MAX_LENGTH
    with pytest.raises(ContentValidationError):
        validate_message("😀" * (MESSAGE_MAX_LENGTH + 1))
    assert validate_title("字" * TITLE_MAX_LENGTH) == "字" * TITLE_MAX_LENGTH


def test_title_boundaries() -> None:
    assert validate_title(" x ") == "x"
    assert validate_title("a" * TITLE_MAX_LENGTH) == "a" * TITLE_MAX_LENGTH
    with pytest.raises(ContentValidationError) as exc:
        validate_title("a" * (TITLE_MAX_LENGTH + 1))
    assert exc.value.reason == "too_long"
    assert exc.value.field == "title"
    with pytest.raises(ContentValidationError) as exc:
        validate_title("   ")
    assert exc.value.reason == "empty"


def test_error_is_value_error_with_readable_message() -> None:
    with pytest.raises(ValueError, match="不能为空"):
        validate_message("")
    with pytest.raises(ValueError, match="50"):
        validate_title("a" * 51)
