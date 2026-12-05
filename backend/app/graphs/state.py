"""对话图的共享状态（任务 10.25；设计「3. LangGraph 状态与节点」，需求 19.8）。

状态按请求创建独立实例（每次 ``ainvoke`` 传入全新的初始字典），不在请求之间共享任何可变数据。
执行轨迹通过随 ``config["configurable"]`` 传入的 ``TraceRecorder`` 写入，而不放在状态里：
检索整体超时被取消时，已完成步骤的记录不会丢失。
"""

from __future__ import annotations

from typing import Any, Literal, Optional, TypedDict

from app.agents.citations import Citation
from app.agents.history import Turn
from app.retrieval.query_assembly import QueryItem
from app.retrieval.types import ContextParent, FusedCandidate, RankedChild

__all__ = ["ChatState"]


class ChatState(TypedDict, total=False):
    conversation_id: str
    user_message_id: str
    assistant_message_id: str
    query: str  # 用户原始问题
    force_retrieval: bool
    history: list[Turn]  # 最近 10 轮
    route: Literal["simple", "complex"]
    route_source: Literal["router", "forced", "fallback"]
    route_failure: Optional[Literal["failed", "timeout", "invalid"]]
    queries: list[QueryItem]  # [{text, kind: original|rewrite}]
    rewrite_degraded: bool
    candidates: list[FusedCandidate]  # RRF 融合结果
    ranked: list[RankedChild]  # rerank 后（或降级排序）
    parents: list[ContextParent]  # 编号 1..m 的检索上下文
    retrieval_status: Literal["not_run", "ok", "empty", "failed"]
    answer: str
    answer_variant: str
    answer_status: Literal["completed", "interrupted", "failed"]
    answer_error: Any  # LLMError | None
    citations: list[Citation]
