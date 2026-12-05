"""FastAPI 应用工厂。

启动方式（Electron backend-manager）::

    python -m uvicorn app.main:app --host 127.0.0.1 --port <port> --loop app.main:selector_loop_factory

``app`` 是惰性创建的模块属性：首次被访问（uvicorn 导入时）才读取环境变量并构造应用，
因此在测试里 ``import app.main`` 不要求设置 ``IDOL0_API_TOKEN``，测试请直接调用 ``create_app(config)``。

扩展点（后续任务只新增模块，不修改本文件）：
1. 路由：``app/api/`` 下每个公开模块导出 ``router``，以 ``/api`` 前缀挂载；
   若还导出 ``root_router``，则额外无前缀挂载（仅用于 ``/health`` 等需要兼容裸路径的端点）。
2. 服务生命周期：若存在 ``app/services.py`` 且导出 ``service_lifespan(app)``
   （``contextlib.asynccontextmanager`` 形式的异步上下文管理器），lifespan 会进入它；
   其中可以创建连接池 / ServiceContainer 并发现 ``app/wiring/`` 下各模块的 ``register(container)``。
   进入时 ``app.state.config`` 与 ``app.state.event_bus`` 已可用。
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import inspect
import logging
import pkgutil
import signal
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from types import ModuleType

from fastapi import APIRouter, FastAPI
from starlette.middleware.cors import CORSMiddleware

from app import api as api_package
from app.config import VERSION, AppConfig, load_config
from app.events import EventBus, get_event_bus
from app.security import LocalAuthMiddleware

logger = logging.getLogger(__name__)

API_PREFIX = "/api"
SERVICES_MODULE = "app.services"

ShutdownCallback = Callable[[], Awaitable[None] | None]


def selector_loop_factory() -> asyncio.AbstractEventLoop:
    """psycopg 异步模式在 Windows 上不支持 ProactorEventLoop，而 uvicorn 在 Windows 默认使用它。

    启动命令需加上 ``--loop app.main:selector_loop_factory``（或设置环境变量
    ``UVICORN_LOOP=app.main:selector_loop_factory``）；否则 lifespan 会检测到不兼容的事件循环，
    将数据库标记为不可用并在 ``/health`` 中给出原因。
    """
    return asyncio.SelectorEventLoop()


def discover_api_modules() -> list[ModuleType]:
    """导入 ``app.api`` 下所有公开子模块（按模块名排序，保证挂载顺序确定）。"""
    modules: list[ModuleType] = []
    for info in sorted(pkgutil.iter_modules(api_package.__path__), key=lambda i: i.name):
        if info.name.startswith("_"):
            continue
        modules.append(importlib.import_module(f"{api_package.__name__}.{info.name}"))
    return modules


def mount_routers(app: FastAPI) -> list[str]:
    """挂载自动发现的路由，返回已挂载的模块名。导入失败直接抛出（启动失败比静默缺路由更好排查）。"""
    mounted: list[str] = []
    for module in discover_api_modules():
        router = getattr(module, "router", None)
        root_router = getattr(module, "root_router", None)
        if router is None and root_router is None:
            logger.warning("api 模块 %s 未导出 router，已跳过", module.__name__)
            continue
        if isinstance(router, APIRouter):
            app.include_router(router, prefix=API_PREFIX)
        if isinstance(root_router, APIRouter):
            app.include_router(root_router)
        mounted.append(module.__name__)
    return mounted


async def _default_request_shutdown(bus: EventBus) -> None:
    """默认的优雅关闭：先结束 SSE 订阅（否则 uvicorn 会等长连接），再向自身发 SIGINT。

    uvicorn 在主线程安装了 SIGINT 处理器，收到后置 ``should_exit``，走 lifespan 关闭流程。
    """
    bus.close()
    await asyncio.sleep(0.05)  # 让 202 响应先落到套接字
    signal.raise_signal(signal.SIGINT)


def _services_lifespan(app: FastAPI):
    """若 ``app/services.py`` 存在，返回其 ``service_lifespan(app)``；否则返回 None。"""
    if importlib.util.find_spec(SERVICES_MODULE) is None:
        return None
    module = importlib.import_module(SERVICES_MODULE)
    factory = getattr(module, "service_lifespan", None)
    return factory(app) if factory is not None else None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    bus: EventBus = app.state.event_bus
    bus.reopen()
    async with AsyncExitStack() as stack:
        services = _services_lifespan(app)
        if services is not None:
            await stack.enter_async_context(services)
        try:
            yield
        finally:
            # 先结束所有 SSE 订阅，再让服务按逆序清理
            bus.close()


def create_app(
    config: AppConfig | None = None,
    *,
    event_bus: EventBus | None = None,
    request_shutdown: ShutdownCallback | None = None,
) -> FastAPI:
    """构造应用。``config`` 缺省时从环境变量读取（缺少 token 会抛 ``ConfigError``）。

    ``request_shutdown`` 供测试替换默认的"向自身发 SIGINT"行为。
    """
    config = config or load_config()
    bus = event_bus or get_event_bus()

    app = FastAPI(
        title="idol0 backend",
        version=VERSION,
        lifespan=lifespan,
        # 文档页与 OpenAPI 对本地桌面应用没有价值，关闭以缩小暴露面
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.config = config
    app.state.event_bus = bus

    async def _shutdown() -> None:
        # 始终是 async 函数，BackgroundTasks 才会在事件循环内执行而不是丢进线程池
        if request_shutdown is None:
            await _default_request_shutdown(bus)
            return
        result = request_shutdown()
        if inspect.isawaitable(result):
            await result

    app.state.request_shutdown = _shutdown

    mount_routers(app)

    # add_middleware 后添加者在外层：CORS 在最外，先处理预检并给错误响应加 CORS 头；鉴权在其内侧
    app.add_middleware(LocalAuthMiddleware, token=config.api_token)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.cors_origins),
        allow_origin_regex=config.cors_origin_regex,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        allow_credentials=False,
    )
    return app


_app: FastAPI | None = None


def __getattr__(name: str) -> FastAPI:
    # 供 ``uvicorn app.main:app`` 使用的惰性模块属性
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
