"""本地 API 鉴权中间件单元测试。

Validates: Requirements 1.1
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.config import ENV_API_TOKEN, AppConfig, ConfigError, load_config
from app.main import create_app
from app.security import extract_bearer, is_valid_host, token_matches

TOKEN = "test-token-0123456789abcdef"
PORT = 8765
BASE_URL = f"http://127.0.0.1:{PORT}"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def shutdown_calls() -> list[int]:
    return []


@pytest.fixture
def client(shutdown_calls: list[int], tmp_path):
    # 必须注入 request_shutdown，否则默认实现会向 pytest 进程发 SIGINT
    app = create_app(
        AppConfig(api_token=TOKEN, data_dir=tmp_path),
        request_shutdown=lambda: shutdown_calls.append(1),
    )
    # 默认主机名 testserver 会被 Host 校验拒绝，必须用 127.0.0.1:<port>
    with TestClient(app, base_url=BASE_URL) as c:
        yield c


# ---------------------------------------------------------------- 401 场景


@pytest.mark.parametrize("path", ["/api/health", "/health"])
def test_missing_token_returns_401(client: TestClient, path: str) -> None:
    r = client.get(path)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "header",
    [
        f"Bearer {TOKEN}x",  # 多一位
        f"Bearer {TOKEN[:-1]}",  # 少一位
        "Bearer wrong",
        "Bearer ",  # 空凭据
        "Bearer",  # 无凭据
        "",  # 空头
    ],
)
def test_wrong_token_returns_401(client: TestClient, header: str) -> None:
    r = client.get("/api/health", headers={"Authorization": header})
    assert r.status_code == 401


@pytest.mark.parametrize(
    "header",
    [
        f"Basic {TOKEN}",
        f"Token {TOKEN}",
        TOKEN,  # 没有 scheme
    ],
)
def test_non_bearer_scheme_returns_401(client: TestClient, header: str) -> None:
    r = client.get("/api/health", headers={"Authorization": header})
    assert r.status_code == 401


def test_non_ascii_token_returns_401_without_error(client: TestClient) -> None:
    # httpx 对 str 头值只接受 ASCII，用 bytes 发送原始 UTF-8
    r = client.get("/api/health", headers={"Authorization": "Bearer 令牌é".encode()})
    assert r.status_code == 401


def test_non_ascii_header_does_not_crash_compare() -> None:
    # hmac.compare_digest 对含非 ASCII 的 str 会抛 TypeError，token_matches 必须规避
    assert token_matches("令牌", TOKEN) is False
    assert token_matches(TOKEN, TOKEN) is True
    assert token_matches(None, TOKEN) is False


def test_extract_bearer_is_case_insensitive_on_scheme() -> None:
    assert extract_bearer(f"bearer {TOKEN}") == TOKEN
    assert extract_bearer(f"BEARER {TOKEN}") == TOKEN
    assert extract_bearer(None) is None
    assert extract_bearer("Basic abc") is None


# ---------------------------------------------------------------- Host 校验


@pytest.mark.parametrize(
    "host",
    [
        "evil.com",
        "evil.com:8765",
        "localhost:8765",  # 仅接受 127.0.0.1
        f"127.0.0.1:{PORT + 1}",  # 端口与监听端口不符
        "127.0.0.1:abc",
        "127.0.0.1.evil.com:8765",
    ],
)
def test_wrong_host_returns_400_even_with_valid_token(client: TestClient, host: str) -> None:
    r = client.get("/api/health", headers={**AUTH, "Host": host})
    assert r.status_code == 400


def test_wrong_host_checked_before_auth(client: TestClient) -> None:
    # 无 token 且 Host 错误：先按 Host 拒绝（400），不泄露鉴权信息
    r = client.get("/api/health", headers={"Host": "evil.com"})
    assert r.status_code == 400


def test_is_valid_host_rules() -> None:
    assert is_valid_host("127.0.0.1:8765", 8765)
    assert not is_valid_host("127.0.0.1:8766", 8765)
    assert not is_valid_host(None, 8765)
    assert not is_valid_host("", 8765)
    assert not is_valid_host("localhost:8765", 8765)
    # 裸主机名只在监听 80 端口（或端口未知）时接受
    assert is_valid_host("127.0.0.1", 80)
    assert not is_valid_host("127.0.0.1", 8765)
    # 端口未知时仍要求主机为 127.0.0.1
    assert is_valid_host("127.0.0.1:1234", None)
    assert not is_valid_host("evil.com:1234", None)


# ---------------------------------------------------------------- 放行场景


@pytest.mark.parametrize("path", ["/api/health", "/health"])
def test_valid_token_reaches_health(client: TestClient, path: str) -> None:
    r = client.get(path, headers=AUTH)
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_unknown_route_with_valid_token_is_404_not_401(client: TestClient) -> None:
    assert client.get("/api/does-not-exist", headers=AUTH).status_code == 404


# ---------------------------------------------------------------- CORS 预检


def _preflight(client: TestClient, origin: str, path: str = "/api/health"):
    return client.options(
        path,
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "Authorization",
        },
    )


@pytest.mark.parametrize("origin", ["http://localhost:5173", "app://."])
def test_options_preflight_allowed_origin_without_token(client: TestClient, origin: str) -> None:
    r = _preflight(client, origin)
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == origin
    assert "authorization" in r.headers["access-control-allow-headers"].lower()


def test_options_preflight_disallowed_origin_rejected(client: TestClient) -> None:
    r = _preflight(client, "https://evil.com")
    assert r.status_code == 400
    assert "access-control-allow-origin" not in r.headers


def test_cors_headers_present_on_401_for_allowed_origin(client: TestClient) -> None:
    # 渲染进程需要能读到 401 状态码
    r = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert r.status_code == 401
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_no_cors_headers_for_disallowed_origin_on_authorized_request(client: TestClient) -> None:
    r = client.get("/api/health", headers={**AUTH, "Origin": "https://evil.com"})
    assert "access-control-allow-origin" not in r.headers


# ---------------------------------------------------------------- 关闭端点


@pytest.mark.parametrize("path", ["/api/internal/shutdown", "/internal/shutdown"])
def test_shutdown_requires_token(client: TestClient, shutdown_calls: list[int], path: str) -> None:
    assert client.post(path).status_code == 401
    assert client.post(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert shutdown_calls == []


@pytest.mark.parametrize("path", ["/api/internal/shutdown", "/internal/shutdown"])
def test_shutdown_with_token_triggers_injected_callback(
    client: TestClient, shutdown_calls: list[int], path: str
) -> None:
    r = client.post(path, headers=AUTH)
    assert r.status_code == 202
    assert shutdown_calls == [1]


def test_shutdown_rejected_for_wrong_host(client: TestClient, shutdown_calls: list[int]) -> None:
    r = client.post("/api/internal/shutdown", headers={**AUTH, "Host": "evil.com"})
    assert r.status_code == 400
    assert shutdown_calls == []


def test_async_shutdown_callback_is_awaited(tmp_path) -> None:
    calls: list[int] = []

    async def cb() -> None:
        calls.append(1)

    app = create_app(AppConfig(api_token=TOKEN, data_dir=tmp_path), request_shutdown=cb)
    with TestClient(app, base_url=BASE_URL) as c:
        assert c.post("/api/internal/shutdown", headers=AUTH).status_code == 202
    assert calls == [1]


# ---------------------------------------------------------------- WebSocket


@pytest.mark.parametrize("headers", [{}, AUTH])
def test_websocket_always_rejected(client: TestClient, headers: dict[str, str]) -> None:
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/api/ws", headers=headers):
            pass
    assert exc.value.code == 1008


# ---------------------------------------------------------------- 配置


@pytest.mark.parametrize("env", [{}, {ENV_API_TOKEN: ""}, {ENV_API_TOKEN: "   "}])
def test_load_config_without_token_raises_config_error(env: dict[str, str]) -> None:
    with pytest.raises(ConfigError):
        load_config(env)


def test_load_config_with_token_ok() -> None:
    assert load_config({ENV_API_TOKEN: TOKEN}).api_token == TOKEN


def test_create_app_without_token_does_not_degrade_to_no_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_API_TOKEN, raising=False)
    with pytest.raises(ConfigError):
        create_app()


def test_middleware_rejects_empty_token() -> None:
    from app.security import LocalAuthMiddleware

    with pytest.raises(ValueError):
        LocalAuthMiddleware(lambda *a: None, token="")  # type: ignore[arg-type]
