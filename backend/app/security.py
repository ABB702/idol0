"""本地 API 鉴权：Bearer token + Host 头校验（纯 ASGI 中间件，不缓冲响应体，SSE 安全）。

规则（设计文档"本地 API 认证"）：
- 所有 HTTP 请求的 ``Host`` 必须是 ``127.0.0.1:<实际监听端口>``，否则 400（防 DNS 重绑定）。
- 除 ``OPTIONS`` 外，所有路由（含 /health）都要求 ``Authorization: Bearer <token>``，
  用 ``hmac.compare_digest`` 比较；缺失或错误返回 401。
- WebSocket 一律拒绝（本应用不使用）。

中间件应放在 CORSMiddleware 的内侧：CORS 预检由 CORS 中间件直接应答，
401/400 响应也能带上 CORS 头，渲染进程才能读到状态码。
"""

from __future__ import annotations

import hmac
import json

from starlette.types import ASGIApp, Message, Receive, Scope, Send

ALLOWED_HOST = "127.0.0.1"


def _get_header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", ()):
        if key == name:
            return value.decode("latin-1")
    return None


def is_valid_host(host_header: str | None, server_port: int | None) -> bool:
    """``host_header`` 必须是 127.0.0.1:<port>；port 取自实际监听套接字。

    监听端口为 80 时浏览器会省略端口，因此额外接受裸 ``127.0.0.1``。
    ``server_port`` 未知（如 unix socket）时，接受任意端口但主机仍须为 127.0.0.1。
    """
    if not host_header:
        return False
    host, sep, port = host_header.partition(":")
    if host != ALLOWED_HOST:
        return False
    if not sep:
        return server_port in (None, 80)
    if not port.isascii() or not port.isdigit():
        return False
    return server_port is None or int(port) == server_port


def extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, credentials = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return None
    credentials = credentials.strip()
    return credentials or None


def token_matches(provided: str | None, expected: str) -> bool:
    if provided is None:
        return False
    # 先编码为字节：compare_digest 对含非 ASCII 字符的 str 会抛 TypeError
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


async def _send_json(send: Send, status: int, body: dict, extra_headers: list[tuple[bytes, bytes]] | None = None) -> None:
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = [
        (b"content-type", b"application/json; charset=utf-8"),
        (b"content-length", str(len(payload)).encode()),
        *(extra_headers or []),
    ]
    start: Message = {"type": "http.response.start", "status": status, "headers": headers}
    await send(start)
    await send({"type": "http.response.body", "body": payload})


class LocalAuthMiddleware:
    def __init__(self, app: ASGIApp, *, token: str) -> None:
        if not token:
            raise ValueError("token 不能为空")
        self.app = app
        self._token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope["type"]
        if scope_type == "lifespan":
            await self.app(scope, receive, send)
            return

        if scope_type == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return

        # 其余视为 http
        server = scope.get("server")
        server_port = server[1] if server else None
        if not is_valid_host(_get_header(scope, b"host"), server_port):
            await _send_json(send, 400, {"detail": "Invalid host header"})
            return

        if scope["method"] != "OPTIONS":
            provided = extract_bearer(_get_header(scope, b"authorization"))
            if not token_matches(provided, self._token):
                await _send_json(
                    send,
                    401,
                    {"detail": "Unauthorized"},
                    [(b"www-authenticate", b"Bearer")],
                )
                return

        await self.app(scope, receive, send)
