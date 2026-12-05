"""Evaluator_Agent：单次评测请求与"解析校验 → 重试"判定（任务 10.23；需求 17.2–17.7、17.14、18.1–18.4）。

本模块只包含与图编排无关的部分，便于单独测试：

- :func:`build_request`：评测提示词填充（仅一条 user 消息，不带 Answer_Agent 的系统提示词与会话历史，
  需求 19.5）；检索上下文为已格式化的资料文本（见 :func:`app.agents.eval_prompt.format_retrieved_context`）；
- :meth:`Evaluator.request_once`：发出**一次**评测请求并给出结果或失败留痕（:class:`RequestOutcome`），
  不抛出业务异常；
- 请求次数的上限与"何时停止"见 :func:`should_retry`。

两类重试分开计数（需求 18.3）：

- LLM_Client 内部针对限流 / 超时的退避重试（需求 20.4，1、2、4 秒最多 3 次）发生在 ``llm.complete`` 内部；
- 本模块的"评测请求次数"只在输出未通过校验或请求超时时增加，单次评测最多 3 次请求（首次 + 重试 2 次）。

失败留痕（``EvalAttempt``）：

- 输出未通过校验：``raw`` 为模型原始输出，类别为 :class:`EvalFailureCategory` 对应取值；
- 请求超时（含 LLM_Client 退避重试后仍超时）：``raw`` 为空串，类别 ``timeout``，评测可继续下一次请求；
- 其他调用失败（鉴权失败、余额不足、参数错误、网络错误、限流重试耗尽）：不会因再请求而好转，评测立即失败
  （需求 17.14"按需求 20 重试后仍调用失败"）。``failure_category`` 只有需求 18.4 列出的六类，没有更贴切的取值，
  这里记为 ``timeout``（请求未得到可用输出），``raw`` 写明真实原因（如 ``[调用失败：鉴权失败] ...``）。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol

from app.agents.eval_parse import (
    EvalFailureCategory,
    EvalParseError,
    EvaluationResult,
    apply_conflict_rule,
    parse_validate,
)
from app.agents.eval_prompt import fill_evaluation_prompt
from app.db.eval_repo import EvalAttempt
from app.llm.errors import LLMError, LLMErrorKind

logger = logging.getLogger(__name__)

__all__ = [
    "EVAL_MAX_REQUESTS",
    "EVAL_REQUEST_TIMEOUT",
    "EVAL_TEMPERATURE",
    "EvalInput",
    "Evaluator",
    "EvaluatorLLM",
    "RequestOutcome",
    "build_request",
    "should_retry",
]

EVAL_REQUEST_TIMEOUT: Final = 60.0  # 单次评测请求（需求 17.14、18.3）
EVAL_MAX_REQUESTS: Final = 3  # 首次 + 重试 2 次（需求 18.3）
EVAL_TEMPERATURE: Final = 0.0
EVAL_MAX_TOKENS: Final = 2000


class EvaluatorLLM(Protocol):
    """Evaluator 需要的最小 LLM 接口（``LLMClient.complete`` 的子集）。"""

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


@dataclass(frozen=True, slots=True)
class EvalInput:
    """评测输入（四项）：重试与"重新评测"时保持不变（需求 18.3、18.7）。"""

    query: str
    retrieved_context: str  # 已格式化的资料文本；无检索上下文时为空串
    ground_truth: str
    llm_answer: str


@dataclass(frozen=True, slots=True)
class RequestOutcome:
    """一次评测请求的结果。``result`` 与 ``attempt`` 恰有一个非空语义：成功时 ``attempt`` 记录原始输出。

    - ``result``：通过校验（并已应用"检索上下文为空 → conflict_disclosure=1.00"规则）的评测结果；
    - ``attempt``：本次请求的留痕；成功时 ``failure_category`` 为 ``None``；
    - ``fatal``：失败且无需（不应）再请求（非超时类的调用失败）。
    """

    attempt: EvalAttempt
    result: EvaluationResult | None = None
    fatal: bool = False

    @property
    def ok(self) -> bool:
        return self.result is not None


def build_request(data: EvalInput) -> list[dict[str, str]]:
    """构造评测请求消息：仅一条 user 消息，内容为填充后的评测提示词。"""
    prompt = fill_evaluation_prompt(
        data.query, data.retrieved_context, data.ground_truth, data.llm_answer
    )
    return [{"role": "user", "content": prompt}]


def should_retry(attempts: Sequence[EvalAttempt], last: RequestOutcome) -> bool:
    """最近一次请求失败后是否还应再请求：未成功、非致命、且已发出的请求不足 3 次。"""
    return not last.ok and not last.fatal and len(attempts) < EVAL_MAX_REQUESTS


class Evaluator:
    """发出评测请求并解析校验。无状态，可在多个评测之间共享。"""

    def __init__(self, llm: EvaluatorLLM, *, timeout: float = EVAL_REQUEST_TIMEOUT) -> None:
        self._llm = llm
        self._timeout = timeout

    async def request_once(
        self, messages: Sequence[dict[str, str]], retrieved_context: str
    ) -> RequestOutcome:
        """发出一次评测请求（temperature=0，JSON 输出模式），解析并校验输出。

        不抛出业务异常；仅 ``asyncio.CancelledError`` 向外传播。
        """
        try:
            raw = await asyncio.wait_for(
                self._llm.complete(
                    messages,
                    timeout=self._timeout,
                    json_mode=True,
                    temperature=EVAL_TEMPERATURE,
                    max_tokens=EVAL_MAX_TOKENS,
                    call_type="evaluation",
                ),
                # LLM_Client 的退避重试发生在 complete 内部，这里的外层时限只兜底极端卡死，
                # 取每次尝试超时 × 4 次尝试 + 退避等待（1+2+4 秒）之上的宽裕值。
                self._timeout * 4 + 30.0,
            )
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            return RequestOutcome(EvalAttempt("", EvalFailureCategory.TIMEOUT.value))
        except LLMError as err:
            return self._llm_failure(err)
        except Exception as exc:  # noqa: BLE001 - 注入的客户端可能抛出任意异常
            logger.warning("评测请求出现未预期的错误：%s: %s", type(exc).__name__, exc)
            return RequestOutcome(
                EvalAttempt(f"[调用失败：{type(exc).__name__}] {exc}", EvalFailureCategory.TIMEOUT.value),
                fatal=True,
            )

        try:
            result = parse_validate(raw)
        except EvalParseError as err:
            return RequestOutcome(EvalAttempt(raw, err.category.value))
        return RequestOutcome(
            EvalAttempt(raw, None), result=apply_conflict_rule(result, retrieved_context)
        )

    @staticmethod
    def _llm_failure(err: LLMError) -> RequestOutcome:
        if err.kind is LLMErrorKind.TIMEOUT:
            return RequestOutcome(EvalAttempt("", EvalFailureCategory.TIMEOUT.value))
        raw = f"[调用失败：{err.display_category}] {err}"
        return RequestOutcome(EvalAttempt(raw, EvalFailureCategory.TIMEOUT.value), fatal=True)
