"""对话图（任务 10.25；需求 4.2、4.3、4.5、4.6、19.1、19.3、19.6、19.8）。

::

    START → route_gate ─┬─ 强制检索 ───────────────┐
                        └─ router ─┬─ simple ──────┼──→ answer → END
                                   └─ complex/兜底 → retrieval_agent ─┘

- ``route_gate``：``force_retrieval`` 为真写入 ``complex / forced``，直接进入 ``retrieval_agent``（不调用 Router）；
- ``router``：:func:`app.agents.router.route_message`（10 秒超时，失败 / 超时 / 非法输出兜底为 ``complex / fallback``）；
- ``retrieval_agent``：对父图是一个节点，整体 ``asyncio.wait_for(pipeline.run(...), 30)``；超时或抛出异常置
  ``retrieval_status=failed`` 且上下文为空（检索管线自身不抛异常，这里是兜底）；
- 直接回答路径（``simple``）：检索步骤在执行轨迹中记为"未执行"（skipped），``retrieval_status=not_run``；
- ``answer``：:func:`app.agents.answer.generate_answer`，token 经 ``get_stream_writer()`` 推送。

运行时依赖通过 ``config["configurable"]`` 传入（每次请求各自一份，互不共享）：

- ``deps``：:class:`ChatDeps`（LLM、检索管线、设置提供者）；
- ``trace``：``TraceRecorder``（见 :func:`app.trace.trace_config`）；
- ``progress``：可选的 :class:`app.agents.answer.AnswerProgress`，调用方据此在取消时读取已生成的部分正文。

自定义流事件（``stream_mode="custom"``）：``route``、``retrieval``（由节点写入）与 ``token``（由 Answer_Agent 写入），
载荷形如 ``{"event": <名称>, "data": {...}}``，与 SSE 事件同形。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from app.agents.answer import AnswerProgress, generate_answer
from app.agents.router import route_message
from app.graphs.state import ChatState
from app.retrieval.pipeline import PipelineConfig, RetrievalPipeline
from app.settings.schema import Settings
from app.trace import describe_error, get_recorder

logger = logging.getLogger(__name__)

__all__ = [
    "RETRIEVAL_TIMEOUT_SECONDS",
    "ChatDeps",
    "build_chat_graph",
    "retrieval_event",
    "route_event",
]

RETRIEVAL_TIMEOUT_SECONDS = 30.0  # 需求 19.6：检索整体超时
STEP_ROUTER = "router"
STEP_RETRIEVAL = "retrieval_agent"
STEP_ANSWER = "answer"


@dataclass(slots=True)
class ChatDeps:
    llm: Any  # LLMClient：complete + stream_chat
    pipeline: RetrievalPipeline
    settings_provider: Callable[[], Awaitable[Settings]]
    retrieval_timeout: float = RETRIEVAL_TIMEOUT_SECONDS


def route_event(state: ChatState) -> dict[str, Any]:
    return {
        "event": "route",
        "data": {
            "route": state["route"],
            "route_source": state["route_source"],
            "route_failure": state.get("route_failure"),
        },
    }


def retrieval_event(state: ChatState) -> dict[str, Any]:
    return {
        "event": "retrieval",
        "data": {
            "status": state["retrieval_status"],
            "queries": [{"text": q.text, "kind": q.kind} for q in state.get("queries", [])],
            "parents": len(state.get("parents", [])),
        },
    }


def _deps(config: RunnableConfig) -> ChatDeps:
    return config["configurable"]["deps"]


def _emit(payload: dict[str, Any]) -> None:
    try:
        get_stream_writer()(payload)
    except Exception:  # noqa: BLE001 - 不在流式上下文中（如直接调用节点的测试）时忽略
        pass


# --------------------------------------------------------------------------- 节点


async def route_gate(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
    if state.get("force_retrieval"):
        update: dict[str, Any] = {"route": "complex", "route_source": "forced", "route_failure": None}
        await get_recorder(config).skip(STEP_ROUTER, detail={"reason": "强制检索知识库"})
        _emit(route_event({**state, **update}))  # type: ignore[arg-type]
        return update
    return {}


def after_gate(state: ChatState) -> str:
    return "retrieval_agent" if state.get("route_source") == "forced" else "router"


async def router_node(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
    deps = _deps(config)
    rec = get_recorder(config)
    started = time.perf_counter()
    decision = await route_message(deps.llm, state["query"], state.get("history", []))
    update: dict[str, Any] = {
        "route": decision.route,
        "route_source": decision.route_source,
        "route_failure": decision.route_failure,
    }
    failed = decision.route_failure is not None
    await rec.record(
        STEP_ROUTER,
        "failed" if failed else "success",
        duration_ms=int((time.perf_counter() - started) * 1000),
        error=f"路由{decision.route_failure}，兜底走知识库检索" if failed else None,
        detail={"route": decision.route, "route_source": decision.route_source},
    )
    _emit(route_event({**state, **update}))  # type: ignore[arg-type]
    return update


def after_router(state: ChatState) -> str:
    return "answer" if state["route"] == "simple" else "retrieval_agent"


async def retrieval_node(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
    deps = _deps(config)
    rec = get_recorder(config)
    started = time.perf_counter()
    failure: str | None = None
    try:
        settings = await deps.settings_provider()
        cfg = PipelineConfig(
            top_n=settings.retrieval.top_n,
            top_k=settings.retrieval.top_k,
            rerank_threshold=settings.retrieval.rerank_threshold,
            context_char_budget=settings.retrieval.context_char_budget,
        )
        result = await asyncio.wait_for(
            deps.pipeline.run(state["query"], state.get("history", []), cfg, rec),
            deps.retrieval_timeout,
        )
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        failure = f"检索整体超时（{deps.retrieval_timeout:g} 秒）"
    except Exception as exc:  # noqa: BLE001 - 管线自身不抛异常，这里兜底
        failure = describe_error(exc)

    if failure is not None:
        logger.error("检索失败：%s", failure)
        update: dict[str, Any] = {
            "retrieval_status": "failed",
            "parents": [],
            "ranked": [],
            "candidates": [],
            "queries": state.get("queries", []),
        }
    else:
        update = {
            "retrieval_status": result.status,
            "queries": list(result.queries),
            "rewrite_degraded": result.rewrite_degraded,
            "candidates": list(result.candidates),
            "ranked": list(result.ranked),
            "parents": list(result.parents),
        }
        if result.status == "failed":
            failure = result.failure or "检索失败"
    await rec.record(
        STEP_RETRIEVAL,
        "failed" if update["retrieval_status"] == "failed" else "success",
        duration_ms=int((time.perf_counter() - started) * 1000),
        error=failure,
        detail={"status": update["retrieval_status"], "parents": len(update["parents"])},
    )
    _emit(retrieval_event({**state, **update}))  # type: ignore[arg-type]
    return update


async def answer_node(state: ChatState, config: RunnableConfig) -> dict[str, Any]:
    deps = _deps(config)
    rec = get_recorder(config)
    progress: AnswerProgress | None = config["configurable"].get("progress")
    update: dict[str, Any] = {}
    if state["route"] == "simple":
        # 直接回答路径：不访问知识库，检索步骤记为"未执行"
        await rec.skip(STEP_RETRIEVAL, detail={"reason": "直接回答路径，未执行检索"})
        update["retrieval_status"] = "not_run"
        update["parents"] = []
    status = update.get("retrieval_status") or state.get("retrieval_status", "not_run")

    started = time.perf_counter()
    result = await generate_answer(
        deps.llm,
        query=state["query"],
        history=state.get("history", []),
        route=state["route"],
        retrieval_status=status,
        parents=update.get("parents", state.get("parents", [])),
        progress=progress,
    )
    await rec.record(
        STEP_ANSWER,
        "success" if result.status == "completed" else "failed",
        duration_ms=int((time.perf_counter() - started) * 1000),
        error=str(result.error) if result.error is not None else None,
        detail={"variant": result.variant, "chars": len(result.answer), "citations": len(result.citations)},
    )
    update.update(
        {
            "answer": result.answer,
            "answer_variant": result.variant,
            "answer_status": result.status,
            "answer_error": result.error,
            "citations": result.citations,
        }
    )
    return update


# --------------------------------------------------------------------------- 装配


def build_chat_graph() -> Any:
    """编译对话图。图本身无状态，可在多个并发请求间共享；依赖随每次调用的 config 传入。"""
    graph = StateGraph(ChatState)
    graph.add_node("route_gate", route_gate)
    graph.add_node("router", router_node)
    graph.add_node("retrieval_agent", retrieval_node)
    graph.add_node("answer", answer_node)
    graph.add_edge(START, "route_gate")
    graph.add_conditional_edges("route_gate", after_gate, {"retrieval_agent": "retrieval_agent", "router": "router"})
    graph.add_conditional_edges("router", after_router, {"answer": "answer", "retrieval_agent": "retrieval_agent"})
    graph.add_edge("retrieval_agent", "answer")
    graph.add_edge("answer", END)
    return graph.compile()
