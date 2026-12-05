"""服务容器、装配发现与 /health 的单元测试（不依赖数据库）。

Validates: Requirements 1.8, 9.9, 20.8
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import services
from app import wiring as wiring_package
from app.config import VERSION, AppConfig
from app.events import EventBus
from app.main import create_app

TOKEN = "test-token-0123456789abcdef"
BASE_URL = "http://127.0.0.1:8765"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
FAKE_PASSWORD = "s3cr3t-pw-should-never-leak"


def _client(tmp_path: Path, dsn: str | None = None) -> TestClient:
    config = AppConfig(api_token=TOKEN, db_dsn=dsn, data_dir=tmp_path)
    app = create_app(config, request_shutdown=lambda: None)
    return TestClient(app, base_url=BASE_URL)


def test_health_without_dsn_reports_db_down(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        r = client.get("/health", headers=AUTH)
        assert r.status_code == 200
        body = r.json()
        assert body == {
            "status": "ok",
            "db": {"ok": False, "host": None, "port": None, "name": None, "user": None},
            "pg_jieba": {"ok": False},
            "log_write_ok": True,
            "version": VERSION,
        }
        # /api/health 与 /health 返回相同结构
        assert client.get("/api/health", headers=AUTH).json() == body
    # lifespan 初始化了按日日志文件
    assert list((tmp_path / "logs").glob("backend-*.log"))


def test_health_with_unreachable_db_exposes_info_without_password(tmp_path: Path) -> None:
    dsn = f"postgresql://idol0:{FAKE_PASSWORD}@127.0.0.1:1/idol0_x?connect_timeout=1"
    with _client(tmp_path, dsn) as client:
        r = client.get("/health", headers=AUTH)
        assert FAKE_PASSWORD not in r.text
        body = r.json()
        assert body["status"] == "ok"
        assert body["db"] == {"ok": False, "host": "127.0.0.1", "port": 1, "name": "idol0_x", "user": "idol0"}
        assert body["pg_jieba"] == {"ok": False}
        container = client.app.state.services
        assert container.pool is None and container.db_error
        assert FAKE_PASSWORD not in container.db_error


def test_health_requires_token(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        assert client.get("/health").status_code == 401


# ---------------------------------------------------------------- 装配发现


@pytest.fixture
def fake_wiring_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pkg_dir = tmp_path / "wiring_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "a_ok.py").write_text(
        "def register(container):\n    container.provide('a', 1)\n", encoding="utf-8"
    )
    (pkg_dir / "b_async.py").write_text(
        "async def register(container):\n"
        "    container.provide('b', 2)\n"
        "    async def cleanup():\n"
        "        container.get('calls').append('b_cleanup')\n"
        "    return cleanup\n",
        encoding="utf-8",
    )
    (pkg_dir / "c_broken_import.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    (pkg_dir / "d_raises.py").write_text(
        "def register(container):\n    raise ValueError('bad wiring')\n", encoding="utf-8"
    )
    (pkg_dir / "e_no_register.py").write_text("X = 1\n", encoding="utf-8")
    (pkg_dir / "_private.py").write_text("def register(container):\n    container.provide('p', 0)\n", encoding="utf-8")
    monkeypatch.setattr(wiring_package, "__path__", [str(pkg_dir)])
    yield pkg_dir
    for name in [n for n in sys.modules if n.startswith(f"{wiring_package.__name__}.")]:
        del sys.modules[name]


async def test_run_wiring_discovers_modules_and_isolates_failures(fake_wiring_dir: Path) -> None:
    container = services.ServiceContainer(config=AppConfig(api_token=TOKEN), event_bus=EventBus())
    container.provide("calls", [])

    await services.run_wiring(container)

    assert container.get("a") == 1 and container.get("b") == 2
    assert not container.has("p")  # 下划线开头的模块被忽略
    assert list(container.wiring_errors) == ["app.wiring.d_raises"]
    assert "bad wiring" in container.wiring_errors["app.wiring.d_raises"]

    await container.run_shutdown_callbacks()
    assert container.get("calls") == ["b_cleanup"]


async def test_shutdown_callbacks_run_in_reverse_order_and_survive_errors() -> None:
    container = services.ServiceContainer(config=AppConfig(api_token=TOKEN), event_bus=EventBus())
    order: list[str] = []

    def failing() -> None:
        raise RuntimeError("cleanup failed")

    async def second() -> None:
        order.append("second")

    container.on_shutdown(lambda: order.append("first"))
    container.on_shutdown(failing)
    container.on_shutdown(second)

    await container.run_shutdown_callbacks()
    assert order == ["second", "first"]


def test_provide_rejects_duplicate_and_get_rejects_unknown() -> None:
    container = services.ServiceContainer(config=AppConfig(api_token=TOKEN), event_bus=types.SimpleNamespace())  # type: ignore[arg-type]
    container.provide("x", 1)
    with pytest.raises(ValueError):
        container.provide("x", 2)
    with pytest.raises(KeyError):
        container.get("missing")
