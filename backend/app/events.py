"""全局事件总线：进程内发布 / 订阅，供 ``/events`` SSE 与各后台组件使用。

用法::

    from app.events import publish, get_event_bus

    publish("model_state", {"model": "bge-m3", "state": "ready"})   # 任意线程 / 协程均可调用，不阻塞

    async with get_event_bus().subscribe() as sub:                  # 每个订阅者有独立队列
        async for event in sub:                                     # 总线关闭或 sub.close() 后迭代结束
            ...

约定：
- ``publish`` 是同步、非阻塞、线程安全的；没有订阅者时事件被丢弃（总线不回放历史）。
- 每个订阅者队列有上限（默认 256）。队列满时丢弃该订阅者**最旧**的事件并计入 ``dropped``，
  慢订阅者不会拖慢发布者，也不会影响其他订阅者。
- ``close()`` 之后所有订阅者的迭代结束，新订阅得到已关闭的订阅；``publish`` 变为空操作。
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

DEFAULT_QUEUE_SIZE = 256


@dataclass(frozen=True)
class Event:
    type: str
    data: Any
    ts: float = field(default_factory=time.time)

    def to_sse(self) -> str:
        """序列化为 SSE 帧：``event: <type>\\ndata: <JSON>\\n\\n``。"""
        payload = json.dumps(self.data, ensure_ascii=False, default=str)
        return f"event: {self.type}\ndata: {payload}\n\n"


class Subscription:
    """单个订阅者：独立队列，可异步迭代，可作为（异步）上下文管理器使用。"""

    def __init__(self, bus: EventBus, loop: asyncio.AbstractEventLoop, maxsize: int) -> None:
        self._bus = bus
        self._loop = loop
        self._maxsize = maxsize
        self._buffer: deque[Event] = deque()
        self._wakeup = asyncio.Event()
        self._closed = False
        self.dropped = 0

    # ---- 发布侧（在订阅者所属事件循环线程内调用）----
    def _offer(self, event: Event) -> None:
        if self._closed:
            return
        if len(self._buffer) >= self._maxsize:
            self._buffer.popleft()
            self.dropped += 1
        self._buffer.append(event)
        self._wakeup.set()

    def _shutdown(self) -> None:
        self._closed = True
        self._wakeup.set()

    # ---- 消费侧 ----
    @property
    def closed(self) -> bool:
        return self._closed

    async def get(self) -> Event | None:
        """取下一个事件；订阅已关闭且队列取空后返回 ``None``。"""
        while True:
            if self._buffer:
                return self._buffer.popleft()
            if self._closed:
                return None
            self._wakeup.clear()
            await self._wakeup.wait()

    def close(self) -> None:
        """取消订阅（幂等）。已入队的事件仍可被取完。"""
        self._bus._remove(self)
        if _is_foreign_thread(self._loop):
            try:
                self._loop.call_soon_threadsafe(self._shutdown)
            except RuntimeError:
                pass  # 所属事件循环已关闭
        else:
            self._shutdown()

    def __aiter__(self) -> Subscription:
        return self

    async def __anext__(self) -> Event:
        event = await self.get()
        if event is None:
            raise StopAsyncIteration
        return event

    def __enter__(self) -> Subscription:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> Subscription:
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.close()


def _is_foreign_thread(loop: asyncio.AbstractEventLoop) -> bool:
    try:
        return asyncio.get_running_loop() is not loop
    except RuntimeError:
        return True


class EventBus:
    def __init__(self, *, queue_size: int = DEFAULT_QUEUE_SIZE) -> None:
        self._queue_size = queue_size
        self._lock = threading.Lock()
        self._subs: list[Subscription] = []
        self._closed = False

    def subscribe(self, *, maxsize: int | None = None) -> Subscription:
        """创建订阅。必须在事件循环内调用（订阅绑定当前循环）。"""
        loop = asyncio.get_running_loop()
        sub = Subscription(self, loop, maxsize or self._queue_size)
        with self._lock:
            if self._closed:
                sub._shutdown()
            else:
                self._subs.append(sub)
        return sub

    def publish(self, type: str, data: Any = None) -> None:
        """发布事件给所有订阅者。同步、非阻塞、线程安全；无订阅者时丢弃。"""
        event = Event(type=type, data=data)
        with self._lock:
            if self._closed:
                return
            subs = list(self._subs)
        for sub in subs:
            if _is_foreign_thread(sub._loop):
                try:
                    sub._loop.call_soon_threadsafe(sub._offer, event)
                except RuntimeError:
                    # 订阅者所属事件循环已关闭
                    self._remove(sub)
            else:
                sub._offer(event)

    def close(self) -> None:
        """关闭总线：结束所有订阅者的迭代（用于优雅关闭，避免 SSE 连接拖住退出）。"""
        with self._lock:
            self._closed = True
            subs, self._subs = self._subs, []
        for sub in subs:
            if _is_foreign_thread(sub._loop):
                try:
                    sub._loop.call_soon_threadsafe(sub._shutdown)
                except RuntimeError:
                    pass
            else:
                sub._shutdown()

    def reopen(self) -> None:
        """重新开放已关闭的总线（应用 lifespan 启动时调用，使同一进程内可多次启动应用，如测试）。"""
        with self._lock:
            self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subs)

    def _remove(self, sub: Subscription) -> None:
        with self._lock:
            try:
                self._subs.remove(sub)
            except ValueError:
                pass


_global_bus = EventBus()


def get_event_bus() -> EventBus:
    """进程内唯一的全局事件总线。"""
    return _global_bus


def publish(type: str, data: Any = None) -> None:
    """向全局事件总线发布事件（``get_event_bus().publish`` 的快捷方式）。"""
    _global_bus.publish(type, data)
