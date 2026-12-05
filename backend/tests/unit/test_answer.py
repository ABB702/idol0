"""Answer_Agent 单元测试：注入假 LLM，不发真实网络请求（需求 3.1、4.2、4.8、10.6、11.1、19.6）。"""

from __future__ import annotations

import asyncio

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.agents.answer import (
    AnswerProgress,
    build_answer_messages,
    generate_answer,
    select_variant,
    token_event,
)
from app.agents.history import Turn
from app.agents.prompts import KB_EMPTY_OPENING, KB_FAILED_OPENING, get_answer_prompt
from app.llm.errors import LLMError, LLMErrorKind
from app.retrieval.types import ContextParent


class FakeLLM:
    """按预设片段流式返回；``error`` 在片段全部产出后抛出。"""

    def __init__(self, chunks=(), error: BaseException | None = None, hang: bool = False) -> None:
        self.chunks = list(chunks)
        self.error = error
        self.hang = hang
        self.calls: list[dict] = []

    async def stream_chat(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        for chunk in self.chunks:
            yield chunk
        if self.hang:
            await asyncio.sleep(3600)
        if self.error is not None:
            raise self.error


def parent(n: int, title: str | None = "标题") -> ContextParent:
    return ContextParent(
        parent_chunk_id=f"p{n}",
        document_id=f"d{n}",
        title=title,
        site="站点",
        url=f"https://example.com/{n}",
        content=f"资料原文{n}",
        number=n,
        best_score=1.0,
    )


def collect() -> tuple[list[dict], object]:
    events: list[dict] = []
    return events, events.append


def deltas(events: list[dict]) -> list[str]:
    assert all(e["event"] == "token" for e in events)
    return [e["data"]["delta"] for e in events]


# ---------------------------------------------------------------- 变体选择


@pytest.mark.parametrize("status", ["not_run", "ok", "empty", "failed"])
def test_simple_is_direct(status):
    assert select_variant("simple", status, [parent(1)]) == "direct"


def test_complex_variants():
    assert select_variant("complex", "ok", [parent(1)]) == "kb"
    assert select_variant("complex", "empty") == "kb_empty"
    assert select_variant("complex", "failed") == "kb_failed"
    assert select_variant("complex", "not_run") == "kb_failed"
    assert select_variant("complex", "ok", []) == "kb_failed"


# ---------------------------------------------------------------- 消息构造


def test_kb_messages_contain_numbered_context_and_history():
    history = [Turn(f"问{i}", f"答{i}") for i in range(12)]
    msgs = build_answer_messages("kb", "新问题", history, [parent(1), parent(2, title=None)])
    assert msgs[0] == {"role": "system", "content": get_answer_prompt("kb")}
    assert len(msgs) == 1 + 10 * 2 + 1
    assert msgs[1]["content"] == "问2" and msgs[-2]["content"] == "答11"
    last = msgs[-1]
    assert last["role"] == "user"
    assert "[1] 标题｜站点｜https://example.com/1\n资料原文1" in last["content"]
    assert "[2] https://example.com/2｜站点｜https://example.com/2\n资料原文2" in last["content"]
    assert last["content"].endswith("用户问题：新问题")


@pytest.mark.parametrize("variant", ["direct", "kb_empty", "kb_failed"])
def test_non_kb_messages_have_no_context(variant):
    msgs = build_answer_messages(variant, "你好", [], [parent(1)])
    assert msgs == [
        {"role": "system", "content": get_answer_prompt(variant)},
        {"role": "user", "content": "你好"},
    ]


# ---------------------------------------------------------------- 生成


async def test_direct_streams_tokens_without_citations():
    llm = FakeLLM(["你", "好 [1]"])
    events, emit = collect()
    result = await generate_answer(llm, query="hi", route="simple", parents=[parent(1)], emit=emit)
    assert deltas(events) == ["你", "好 [1]"]
    assert (result.answer, result.status, result.variant) == ("你好 [1]", "completed", "direct")
    assert result.citations == [] and result.error is None


async def test_kb_extracts_valid_citations_only():
    llm = FakeLLM(["依据资料 [2]", "，另见[1][2][9]。"])
    events, emit = collect()
    result = await generate_answer(
        llm,
        query="q",
        history=[Turn("a", "b")],
        route="complex",
        retrieval_status="ok",
        parents=[parent(1), parent(2)],
        emit=emit,
    )
    assert result.variant == "kb" and result.status == "completed"
    assert [c.n for c in result.citations] == [1, 2]
    assert result.answer == "".join(deltas(events))
    assert llm.calls[0]["messages"][-1]["content"].startswith("检索资料：")


@pytest.mark.parametrize(
    ("status", "opening"), [("empty", KB_EMPTY_OPENING), ("failed", KB_FAILED_OPENING)]
)
async def test_empty_and_failed_emit_opening_first_and_no_citations(status, opening):
    llm = FakeLLM(["\n以下内容不来自知识库\n", "答案 [1]"])
    events, emit = collect()
    result = await generate_answer(
        llm, query="q", route="complex", retrieval_status=status, parents=[parent(1)], emit=emit
    )
    assert deltas(events)[0] == opening
    assert result.answer.startswith(opening) and result.answer == "".join(deltas(events))
    assert result.citations == [] and result.status == "completed"
    assert "检索资料" not in llm.calls[0]["messages"][-1]["content"]


async def test_llm_error_returns_failed_with_partial_answer():
    err = LLMError(LLMErrorKind.TIMEOUT, "超时")
    llm = FakeLLM(["部分"], error=err)
    events, emit = collect()
    result = await generate_answer(
        llm, query="q", route="complex", retrieval_status="failed", emit=emit
    )
    assert result.status == "failed" and result.error is err
    assert result.answer == KB_FAILED_OPENING + "部分"
    assert result.citations == []


async def test_unknown_exception_is_mapped_to_llm_error():
    llm = FakeLLM(error=RuntimeError("boom"))
    result = await generate_answer(llm, query="q", route="simple", emit=lambda _e: None)
    assert result.status == "failed" and isinstance(result.error, LLMError)


async def test_cancel_propagates_and_progress_keeps_partial_text():
    llm = FakeLLM(["前半"], hang=True)
    progress = AnswerProgress()
    task = asyncio.create_task(
        generate_answer(
            llm, query="q", route="simple", emit=lambda _e: None, progress=progress
        )
    )
    for _ in range(5):
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert progress.text == "前半"


def test_token_event_shape():
    assert token_event("x") == {"event": "token", "data": {"delta": "x"}}


# ---------------------------------------------------------------- 属性：无引用 / 开头语


@settings(max_examples=50, deadline=None)
@given(
    chunks=st.lists(st.text(max_size=20), max_size=6),
    status=st.sampled_from(["empty", "failed"]),
    route=st.sampled_from(["simple", "complex"]),
)
def test_property_no_citations_unless_kb(chunks, status, route):
    """**Validates: Requirements 4.8, 10.6, 11.1, 19.6**

    检索为空 / 失败或直接回答时，引用恒为空；空 / 失败时回复以固定开头语开头。
    """
    events, emit = collect()
    result = asyncio.run(
        generate_answer(
            FakeLLM(chunks + ["[1][2]"]),
            query="q",
            route=route,
            retrieval_status=status,
            parents=[parent(1), parent(2)],
            emit=emit,
        )
    )
    assert result.citations == []
    if route == "complex":
        opening = KB_EMPTY_OPENING if status == "empty" else KB_FAILED_OPENING
        assert deltas(events)[0] == opening and result.answer.startswith(opening)
