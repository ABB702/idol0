"""Query_Rewriter：把用户问题改写为 1–2 条检索查询（需求 8.1、8.2、8.3、8.5；设计 6.1）。

分层：

- :func:`rewrite_queries`：底层函数，只返回模型给出的改写查询**原始字符串**列表；
  失败 / 超时 / 全空时抛出 :class:`QueryRewriteError`（带 ``reason``），便于管线在执行轨迹里标注
  "改写失败，仅使用原始问题"。长度 / 去重 / 最多 2 条的过滤不在此处，由
  :func:`app.retrieval.query_assembly.assemble_queries` 负责。
- :func:`rewrite_and_assemble`：便捷函数，不向上层抛错；降级时返回仅含原始问题的列表，
  并携带 ``degraded=True`` 与失败原因，同时写 WARNING 日志（需求 8.3）。

首轮对话（历史为空）时消息里不含任何历史内容，仅基于问题本身（需求 8.5）；
调用方只传入同一会话的历史，本模块不保留任何跨调用状态。
LLM 客户端通过 :class:`RewriterLLM` 协议注入，``app.llm.client.LLMClient`` 满足该协议。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from app.agents.history import Turn
from app.agents.prompts import get_query_rewriter_prompt
from app.llm.errors import LLMError, LLMErrorKind
from app.retrieval.query_assembly import QueryItem, assemble_queries

logger = logging.getLogger("agents.rewriter")

REWRITE_TIMEOUT = 10.0  # 自调用开始起的总时限（需求 8.3）
MAX_HISTORY_TURNS = 10  # 输入的最近对话轮数（需求 8.1）
MAX_TURN_CHARS = 500  # 历史中单条消息送入模型的最大字符数，避免提示过长
REWRITE_MAX_TOKENS = 400
REWRITE_TEMPERATURE = 0.3

FailureReason = Literal["timeout", "llm_error", "invalid_json", "empty"]

_REASON_LABELS: dict[str, str] = {
    "timeout": "调用超时",
    "llm_error": "模型调用失败",
    "invalid_json": "返回内容不是合法的 JSON 或缺少 queries 字段",
    "empty": "改写查询为空",
}


class RewriterLLM(Protocol):
    """Query_Rewriter 需要的最小 LLM 接口（``LLMClient.complete`` 的子集）。"""

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        timeout: float,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        call_type: str = "complete",
        retry: bool = True,
    ) -> str: ...


class QueryRewriteError(Exception):
    """查询改写失败（调用失败 / 超时 / 返回无法解析 / 改写全空）。"""

    def __init__(self, reason: FailureReason, detail: str = "") -> None:
        self.reason: FailureReason = reason
        self.detail = detail
        label = _REASON_LABELS[reason]
        super().__init__(f"{label}：{detail}" if detail else label)


@dataclass(frozen=True, slots=True)
class RewriteResult:
    """改写并组装后的结果。``degraded`` 为 True 时 ``queries`` 仅含原始问题。"""

    queries: list[QueryItem]
    degraded: bool = False
    reason: FailureReason | None = None
    detail: str = ""


# --------------------------------------------------------------------------- 消息构造


def _clip(text: str) -> str:
    text = text.strip()
    return text if len(text) <= MAX_TURN_CHARS else text[:MAX_TURN_CHARS] + "…"


def build_messages(query: str, history: Sequence[Turn]) -> list[dict[str, str]]:
    """构造发给模型的消息：系统提示词 + 一条含（最近 10 轮）历史与最新问题的 user 消息。

    历史为空时不输出任何历史段落。
    """
    recent = list(history)[-MAX_HISTORY_TURNS:]
    parts: list[str] = []
    if recent:
        lines = ["对话历史："]
        for turn in recent:
            lines.append(f"用户：{_clip(turn.user)}")
            lines.append(f"助手：{_clip(turn.assistant)}")
        parts.append("\n".join(lines))
    else:
        parts.append("对话历史：（无，这是本会话的第一条消息）")
    parts.append(f"用户最新问题：{query}")
    return [
        {"role": "system", "content": get_query_rewriter_prompt()},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


# --------------------------------------------------------------------------- 解析

_FENCE_RE = re.compile(r"\A```[^\n`]*\n(.*?)\n?[ \t]*```\Z", re.DOTALL)


def _load_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip().lstrip("\ufeff")
    m = _FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])  # 前后夹杂说明文字时取最外层对象
    for cand in candidates:
        try:
            data = json.loads(cand)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


def parse_rewrites(raw: str) -> list[str]:
    """解析模型输出，返回 ``queries`` 中的字符串项（原样，不过滤长度 / 重复）。

    容忍代码块包裹与多余字段；``queries`` 为单个字符串时视为一条；非字符串项被忽略。
    解析不出 JSON 对象或缺少 ``queries`` 抛 ``invalid_json``；没有任何非空白文本抛 ``empty``。
    """
    data = _load_json_object(raw or "")
    if data is None or "queries" not in data:
        raise QueryRewriteError("invalid_json")
    queries = data["queries"]
    if isinstance(queries, str):
        queries = [queries]
    if not isinstance(queries, list):
        raise QueryRewriteError("invalid_json", "queries 不是列表")
    items = [q for q in queries if isinstance(q, str)]
    if not any(q.strip() for q in items):
        raise QueryRewriteError("empty")
    return items


# --------------------------------------------------------------------------- 对外函数


async def rewrite_queries(
    llm: RewriterLLM,
    query: str,
    history: Sequence[Turn] = (),
    *,
    timeout: float = REWRITE_TIMEOUT,
) -> list[str]:
    """调用模型改写查询，返回改写查询的原始字符串列表。

    ``timeout`` 为自调用开始起的总时限（默认 10 秒，不做退避重试）。
    失败 / 超时 / 全空时抛出 :class:`QueryRewriteError`。
    """
    messages = build_messages(query, history)
    try:
        raw = await asyncio.wait_for(
            llm.complete(
                messages,
                timeout=timeout,
                json_mode=True,
                temperature=REWRITE_TEMPERATURE,
                max_tokens=REWRITE_MAX_TOKENS,
                call_type="query_rewrite",
                retry=False,
            ),
            timeout,
        )
    except TimeoutError as exc:
        raise QueryRewriteError("timeout", f"{timeout:g} 秒内未返回") from exc
    except LLMError as exc:
        reason: FailureReason = "timeout" if exc.kind is LLMErrorKind.TIMEOUT else "llm_error"
        raise QueryRewriteError(reason, str(exc)) from exc
    except Exception as exc:  # 注入的客户端可能抛出任意异常；不让它中断回复生成
        raise QueryRewriteError("llm_error", f"{type(exc).__name__}: {exc}") from exc
    return parse_rewrites(raw)


async def rewrite_and_assemble(
    llm: RewriterLLM,
    query: str,
    history: Sequence[Turn] = (),
    *,
    timeout: float = REWRITE_TIMEOUT,
) -> RewriteResult:
    """改写并组装最终检索查询列表（原始问题 + 过滤后的至多 2 条改写）。

    不向上层抛出改写失败：降级时仅返回原始问题，``degraded=True`` 并带失败原因，同时记录日志。
    """
    try:
        rewrites = await rewrite_queries(llm, query, history, timeout=timeout)
    except QueryRewriteError as err:
        logger.warning("查询改写失败，仅使用原始问题 reason=%s detail=%s", err.reason, err.detail or "-")
        return RewriteResult(assemble_queries(query, None), True, err.reason, err.detail)
    return RewriteResult(assemble_queries(query, rewrites))
