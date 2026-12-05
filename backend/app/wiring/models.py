"""装配本地模型服务（任务 7.12；需求 21.1、21.13、21.17）。

``register(container)`` 创建 Model_Manager、Embedding_Client、Reranker 并登记到服务容器：

- ``model_manager``：:class:`app.models.model_manager.ModelManager`；
- ``embedding``：:class:`app.models.embedding.EmbeddingClient`；
- ``reranker``：:class:`app.models.reranker.Reranker`；
- ``embedding_signal``：:class:`EmbeddingReadySignal`，向调度与更新任务暴露嵌入模型的就绪状态与可订阅的变化通知。

装配发生在 lifespan 内、``yield`` 之前，因此"启动检测与自动加载"放到后台任务里执行，
不阻塞后端通过健康检查（需求 21.1 要求健康检查通过后 10 秒内完成启动检测）。
关闭时取消该后台任务并调用 ``ModelManager.aclose``（取消下载与加载，保留 ``.part`` 以便下次续传）。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable

from app.models.embedding import EMBEDDING_MODEL_NAME, EmbeddingClient
from app.models.manifest import LocalModelState
from app.models.model_manager import ModelManager
from app.models.reranker import Reranker
from app.services import ServiceContainer

logger = logging.getLogger(__name__)

SERVICE_MODEL_MANAGER = "model_manager"
SERVICE_EMBEDDING = "embedding"
SERVICE_RERANKER = "reranker"
SERVICE_EMBEDDING_SIGNAL = "embedding_signal"

ReadyListener = Callable[[bool], None]


class EmbeddingReadySignal:
    """嵌入模型"是否已就绪"的只读视图与变化通知。

    - ``is_ready()``：当前状态是否为"已就绪"，可直接作为调度器的 ``embedding_ready`` 回调；
    - ``subscribe(listener)``：就绪状态在 True / False 之间切换时调用 ``listener(ready)``，
      回调在事件循环线程内同步执行；返回取消订阅的函数。
    """

    def __init__(self, manager: ModelManager) -> None:
        self._manager = manager
        self._listeners: list[ReadyListener] = []
        self._unsubscribe = manager.add_state_listener(self._on_state_change)

    def is_ready(self) -> bool:
        return self._manager.state(EMBEDDING_MODEL_NAME) is LocalModelState.READY

    def subscribe(self, listener: ReadyListener) -> Callable[[], None]:
        self._listeners.append(listener)

        def remove() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return remove

    def close(self) -> None:
        self._unsubscribe()
        self._listeners.clear()

    def _on_state_change(self, model: str, old: LocalModelState, new: LocalModelState) -> None:
        if model != EMBEDDING_MODEL_NAME:
            return
        was_ready = old is LocalModelState.READY
        now_ready = new is LocalModelState.READY
        if was_ready == now_ready:
            return
        for listener in list(self._listeners):
            try:
                listener(now_ready)
            except Exception:  # noqa: BLE001 - 订阅者是外部代码
                logger.exception("嵌入模型就绪信号订阅者出错")


async def _start_in_background(manager: ModelManager) -> None:
    """启动检测 + 对"已下载未加载"的模型立即加载；失败只记录日志。"""
    try:
        await manager.start()
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001
        logger.exception("本地模型启动检测失败")


def register(container: ServiceContainer) -> Callable[[], None]:
    manager = ModelManager(
        container.config.models_dir,
        bus=container.event_bus,
        embedding=EmbeddingClient(),
        reranker=Reranker(),
    )
    signal = EmbeddingReadySignal(manager)
    container.provide(SERVICE_MODEL_MANAGER, manager)
    container.provide(SERVICE_EMBEDDING, manager.embedding)
    container.provide(SERVICE_RERANKER, manager.reranker)
    container.provide(SERVICE_EMBEDDING_SIGNAL, signal)

    start_task = asyncio.create_task(_start_in_background(manager), name="model-manager-start")

    async def shutdown() -> None:
        start_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await start_task
        signal.close()
        await manager.aclose()

    return shutdown  # type: ignore[return-value]  # run_wiring 接受同步或异步的关闭回调
