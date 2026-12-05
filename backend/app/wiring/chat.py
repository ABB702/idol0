"""装配聊天服务（任务 10.26）：登记 ``chat_service``。

装配模块按文件名排序执行，``chat`` 早于 ``evaluator`` 与 ``models``，所以嵌入 / rerank 客户端与评测服务
通过惰性代理在调用时才从容器里取；对应服务未登记时按"模型未就绪"处理（检索降级，需求 21.15、21.16）。
LLM_Client 由 :func:`app.services.ensure_llm_client` 创建并共享。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from app.agents.rewriter import rewrite_and_assemble
from app.chat_service import ChatService
from app.graphs.chat_graph import ChatDeps
from app.models.errors import ModelNotReady
from app.models.embedding import EMBEDDING_MODEL_NAME
from app.models.reranker import RERANKER_MODEL_NAME
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.pipeline import RetrievalPipeline, db_fetchers
from app.services import ServiceContainer, ensure_llm_client

SERVICE_CHAT = "chat_service"


class _LazyEmbedder:
    def __init__(self, container: ServiceContainer) -> None:
        self._c = container

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not self._c.has("embedding"):
            raise ModelNotReady(EMBEDDING_MODEL_NAME)
        return self._c.get("embedding").encode(texts)


class _LazyReranker:
    def __init__(self, container: ServiceContainer) -> None:
        self._c = container

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not self._c.has("reranker"):
            raise ModelNotReady(RERANKER_MODEL_NAME)
        return self._c.get("reranker").score(query, texts)


class _LazyEvaluation:
    def __init__(self, container: ServiceContainer) -> None:
        self._c = container

    def start(self, *args: Any, **kwargs: Any) -> Any:
        if self._c.has("evaluation_service"):
            return self._c.get("evaluation_service").start(*args, **kwargs)
        return None


def register(container: ServiceContainer) -> Callable[[], Any]:
    pool = container.pool
    store = container.settings_store
    llm = ensure_llm_client(container)

    async def rewriter(query: str, history: Any) -> Any:
        return await rewrite_and_assemble(llm, query, history)

    fetch_children, fetch_parents = db_fetchers(pool.connection)
    pipeline = RetrievalPipeline(
        rewriter=rewriter,
        retriever=HybridRetriever(pool.connection, _LazyEmbedder(container)),
        reranker=_LazyReranker(container),
        fetch_children=fetch_children,
        fetch_parents=fetch_parents,
    )
    deps = ChatDeps(llm=llm, pipeline=pipeline, settings_provider=store.get)
    service = ChatService(pool, deps, store.get, evaluation=_LazyEvaluation(container))
    container.provide(SERVICE_CHAT, service)
    return service.aclose
