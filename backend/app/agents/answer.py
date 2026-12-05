"""Answer_Agent：按路由与检索状态流式生成回复（需求 3.1、4.2、4.8、10.6、11.1、19.6；设计 Property 20）。

变体选择（:func:`select_variant`）：

- ``route == "simple"`` → ``direct``：不使用检索上下文，不附引用；
- ``route == "complex"``：``retrieval_status == "ok"`` 且有 Parent → ``kb``（资料编号 1..m，回复可含 ``[n]``）；
  ``empty`` → ``kb_empty``；``failed`` 与其他（含 ``not_run``、``ok`` 但无 Parent）→ ``kb_failed``。

``kb_empty`` / ``kb_failed``：先把固定开头语作为**首个 token** 发出，再让模型作答（提示词要求标注
"以下内容不来自知识库"、不得出现 ``[n]``）。回复正文 = 开头语 + 模型输出；引用来源列表恒为空，
无论模型是否违规输出了 ``[n]``。

上下文 = 最近 10 轮历史 + 检索上下文（仅 ``kb``）。资料作为用户消息的一部分提供，提示词把它们视为不可信数据。

token 推送：``emit`` 缺省时用 LangGraph 的 ``get_stream_writer()``（在图节点内调用）；
推送的 payload 为 ``{"event": "token", "data": {"delta": str}}``（:func:`token_event`），与 SSE ``token`` 事件同形。

结果与异常：

- 模型调用失败不抛出，返回 ``status="failed"`` 并带 :class:`LLMError`；已生成的部分正文保留在 ``answer``。
- 任务被取消（用户停止生成）时 ``CancelledError`` 照常向上传播；已生成的部分正文可从调用方传入的
  :class:`AnswerProgress` 读取，用于保存 ``interrupted`` 回复。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from app.agents.citations import Citation, extract_citations
from app.agents.history import DEFAULT_MAX_TURNS, Turn
from app.agents.prompts import (
    KB_EMPTY_OPENING,
    KB_FAILED_OPENING,
    AnswerVariant,
    get_answer_prompt,
)
from app.llm.errors import LLMError, to_llm_error
from app.retrieval.types import ContextParent

__all__ = [
    "AnswerLLM",
    "AnswerProgress",
    "AnswerResult",
    "build_answer_messages",
    "format_context",
    "generate_answer",
    "select_variant",
    "token_event",
]

Route = Literal["simple", "complex"]
RetrievalStatus = Literal["not_run", "ok", "empty", "failed"]
AnswerStatus = Literal["completed", "interrupted", "failed"]
Emit = Callable[[Any], None]

KB_TEMPERATURE = 0.2  # 依据资料作答，降低发散
FREE_TEMPERATURE = 0.7

_OPENINGS: dict[str, str] = {"kb_empty": KB_EMPTY_OPENING, "kb_failed": KB_FAILED_OPENING}


class AnswerLLM(Protocol):
    """Answer_Agent 需要的最小 LLM 接口（``LLMClient.stream_chat`` 的子集）。"""

    def stream_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        call_type: str = "chat",
    ) -> AsyncIterator[str]: ...


@dataclass(slots=True)
class AnswerProgress:
    """已生成的回复正文（含固定开头语）。生成过程中实时更新，供取消时读取部分内容。"""

    text: str = ""


@dataclass(frozen=True, slots=True)
class AnswerResult:
    """一次回复生成的结果。"""

    answer: str
    status: AnswerStatus
    variant: AnswerVariant
    citations: list[Citation] = field(default_factory=list)
    error: LLMError | None = None


# --------------------------------------------------------------------------- 选择与消息构造


def select_variant(
    route: Route, retrieval_status: RetrievalStatus, parents: Sequence[ContextParent] = ()
) -> AnswerVariant:
    """按路由与检索状态选择提示词变体（纯函数）。"""
    if route == "simple":
        return "direct"
    if retrieval_status == "ok" and parents:
        return "kb"
    if retrieval_status == "empty":
        return "kb_empty"
    return "kb_failed"


def format_context(parents: Sequence[ContextParent]) -> str:
    """把检索上下文格式化为 ``[n] 标题｜站点｜URL`` + Parent 原文的资料段落；标题为空时用 URL。"""
    blocks: list[str] = []
    for parent in parents:
        title = parent.title if parent.title and parent.title.strip() else parent.url
        blocks.append(f"[{parent.number}] {title}｜{parent.site}｜{parent.url}\n{parent.content}")
    return "\n\n".join(blocks)


def build_answer_messages(
    variant: AnswerVariant,
    query: str,
    history: Sequence[Turn] = (),
    parents: Sequence[ContextParent] = (),
) -> list[dict[str, str]]:
    """系统提示词 + 最近 10 轮历史 + 最新用户消息（kb 变体在其中附上检索资料）。"""
    messages: list[dict[str, str]] = [{"role": "system", "content": get_answer_prompt(variant)}]
    for turn in list(history)[-DEFAULT_MAX_TURNS:]:
        messages.append({"role": "user", "content": turn.user})
        messages.append({"role": "assistant", "content": turn.assistant})
    if variant == "kb":
        content = f"检索资料：\n\n{format_context(parents)}\n\n用户问题：{query}"
    else:
        content = query
    messages.append({"role": "user", "content": content})
    return messages


def token_event(delta: str) -> dict[str, Any]:
    """推送给 SSE 层的 token 事件 payload。"""
    return {"event": "token", "data": {"delta": delta}}


def _resolve_emit(emit: Emit | None) -> Emit:
    if emit is not None:
        return emit
    from langgraph.config import get_stream_writer

    return get_stream_writer()


# --------------------------------------------------------------------------- 生成


async def generate_answer(
    llm: AnswerLLM,
    *,
    query: str,
    history: Sequence[Turn] = (),
    route: Route,
    retrieval_status: RetrievalStatus = "not_run",
    parents: Sequence[ContextParent] = (),
    emit: Emit | None = None,
    progress: AnswerProgress | None = None,
) -> AnswerResult:
    """流式生成回复，逐段通过 ``emit`` 推送 token，并返回完整结果。

    ``parents`` 仅在 ``kb`` 变体下作为检索上下文与引用来源；其余变体一律视为空。
    """
    variant = select_variant(route, retrieval_status, parents)
    context: Sequence[ContextParent] = parents if variant == "kb" else ()
    send = _resolve_emit(emit)
    progress = progress if progress is not None else AnswerProgress()
    progress.text = ""

    opening = _OPENINGS.get(variant)
    if opening:
        progress.text = opening
        send(token_event(opening))

    messages = build_answer_messages(variant, query, history, context)
    temperature = KB_TEMPERATURE if variant == "kb" else FREE_TEMPERATURE
    error: LLMError | None = None
    try:
        async for delta in llm.stream_chat(messages, temperature=temperature, call_type="answer"):
            if not delta:
                continue
            progress.text += delta
            send(token_event(delta))
    except Exception as exc:  # CancelledError 不在此列，照常向上传播
        error = to_llm_error(exc)

    answer = progress.text
    if error is not None:
        return AnswerResult(answer, "failed", variant, [], error)
    citations = extract_citations(answer, context) if variant == "kb" else []
    return AnswerResult(answer, "completed", variant, citations)
