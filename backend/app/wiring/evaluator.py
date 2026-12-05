"""装配评测服务（任务 10.23）：登记 ``evaluation_service``，关闭时取消进行中的评测。

LLM_Client 优先使用已登记的 ``llm_client``（由聊天装配提供）；没有则基于设置存储创建一个，
并作为 ``llm_client`` 登记，供其他装配模块共享。装配模块按文件名排序执行，因此本模块
（``evaluator``）早于 ``chat``，自己负责创建并登记共享的 LLM_Client。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.agents.evaluator import Evaluator
from app.graphs.eval_graph import EvaluationService
from app.llm.client import LLMClient
from app.services import ServiceContainer, ensure_llm_client

SERVICE_EVALUATION = "evaluation_service"


def register(container: ServiceContainer) -> Callable[[], Any]:
    llm: LLMClient = ensure_llm_client(container)
    service = EvaluationService(container.pool, Evaluator(llm), container.event_bus)
    container.provide(SERVICE_EVALUATION, service)
    return service.aclose
