"""URL 规范化（需求 22 第 1、2、13、14 条）。

``normalize_url(url, tracking_params)`` 严格按以下顺序处理：

(a) 去除片段标识（``#`` 及其后内容）；
(b) 去除名称以 ``utm_`` 开头的查询参数，以及名称在跟踪参数列表中的查询参数（不区分大小写）；
(c) 协议与主机名转为小写；
(d) 去除与协议对应的默认端口（http 80、https 443）；
(e) 路径不是根路径 ``/`` 时，去除路径末尾的全部 ``/``；
(f) 其余查询参数按参数名的 Unicode 码点升序稳定排序；
(g) 不再剩余任何查询参数时同时去除 ``?``。

实现不依赖 ``urllib.parse`` 的重编码行为：路径、用户信息与查询参数值除上述规则外
逐字符保持原样（不重新做百分号编码），这是幂等性（需求 22 第 2 条）的基础。

不可解析、协议不是 http / https、长度超过 2048 字符或含控制字符的输入返回
"非法"结果（``NormalizedUrl.valid`` 为 False，``reason`` 为 "URL 不合法"），不抛异常（需求 22 第 14 条）。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

MAX_URL_LENGTH = 2048
"""URL 允许的最大字符数。"""

DEFAULT_TRACKING_PARAMS: tuple[str, ...] = ("spm",)
"""跟踪参数列表的默认值（需求 22 第 1 条 (b)）。"""

INVALID_URL_REASON = "URL 不合法"
"""非法 URL 的失败原因（需求 22 第 14 条）。"""

_DEFAULT_PORTS = {"http": 80, "https": 443}
_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.\-]*)://")
_PORT_RE = re.compile(r"^[0-9]+$")
_MAX_PORT = 65535


@dataclass(frozen=True, slots=True)
class NormalizedUrl:
    """规范化结果。

    - 合法时 ``valid`` 为 True，``url`` 为规范化 URL，``reason`` 与 ``detail`` 为 None；
    - 非法时 ``valid`` 为 False，``url`` 为 None，``reason`` 恒为 "URL 不合法"，
      ``detail`` 给出具体的非法原因（仅供日志与调试）。
    """

    valid: bool
    url: str | None = None
    reason: str | None = None
    detail: str | None = None


class _InvalidUrl(Exception):
    """内部使用：解析过程中发现 URL 非法。"""


def _invalid(detail: str) -> NormalizedUrl:
    return NormalizedUrl(valid=False, url=None, reason=INVALID_URL_REASON, detail=detail)


def _has_control_char(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def _parse_host_port(hostport: str) -> tuple[str, str]:
    """把 ``host[:port]`` 拆成 (host, port)，host 保留方括号（IPv6）。port 不含冒号。"""
    if hostport.startswith("["):
        end = hostport.find("]")
        if end < 0:
            raise _InvalidUrl("IPv6 主机缺少 ]")
        host = hostport[: end + 1]
        tail = hostport[end + 1 :]
        inner = host[1:-1]
        if not inner or "[" in inner or "]" in inner:
            raise _InvalidUrl("IPv6 主机不合法")
        if tail == "":
            port = ""
        elif tail.startswith(":"):
            port = tail[1:]
        else:
            raise _InvalidUrl("IPv6 主机后存在多余字符")
    else:
        host, _, port = hostport.partition(":")
        if ":" in port:
            raise _InvalidUrl("主机部分含多个冒号")
        if "[" in host or "]" in host:
            raise _InvalidUrl("主机含方括号")
    if not host or host == "[]":
        raise _InvalidUrl("主机为空")
    if any(ch.isspace() or ch == "\\" for ch in host):
        raise _InvalidUrl("主机含空白或反斜杠")
    return host, port


def _normalize_query(query: str, tracking: frozenset[str]) -> str:
    """规则 (b)、(f)、(g) 中针对查询串的部分，返回不含 ``?`` 的新查询串（可能为空）。"""
    params: list[tuple[str, str]] = []
    for piece in query.split("&"):
        if piece == "":
            # 空参数（如 ``a=1&&b=2`` 中间的空段）不是参数，直接丢弃
            continue
        name = piece.split("=", 1)[0]
        lowered = name.lower()
        if lowered.startswith("utm_") or lowered in tracking:
            continue
        params.append((name, piece))
    # sorted 是稳定排序；str 比较按 Unicode 码点，同名参数保持原有相对顺序
    params.sort(key=lambda item: item[0])
    return "&".join(piece for _, piece in params)


def normalize_url(
    url: str,
    tracking_params: Iterable[str] | None = DEFAULT_TRACKING_PARAMS,
) -> NormalizedUrl:
    """按需求 22 第 1 条把 URL 转换为规范化 URL。

    ``tracking_params`` 为跟踪参数名列表（不区分大小写，空串忽略）；
    传入 None 时使用默认值 ``("spm",)``。永不抛异常。
    """
    try:
        return _normalize(url, tracking_params)
    except _InvalidUrl as exc:
        return _invalid(str(exc))
    except Exception as exc:  # noqa: BLE001 - 需求 22.14：任何异常都只产生"非法"结果
        return _invalid(f"规范化失败：{type(exc).__name__}")


def _normalize(url: object, tracking_params: Iterable[str] | None) -> NormalizedUrl:
    if not isinstance(url, str):
        raise _InvalidUrl("输入不是字符串")
    if len(url) > MAX_URL_LENGTH:
        raise _InvalidUrl(f"长度超过 {MAX_URL_LENGTH} 个字符")
    if _has_control_char(url):
        raise _InvalidUrl("含控制字符")

    if tracking_params is None:
        tracking_params = DEFAULT_TRACKING_PARAMS
    tracking = frozenset(p.lower() for p in tracking_params if isinstance(p, str) and p != "")

    # (a) 去除片段标识
    remainder = url.split("#", 1)[0]

    # 协议：仅允许 http / https，(c) 协议转小写
    match = _SCHEME_RE.match(remainder)
    if match is None:
        raise _InvalidUrl("缺少协议或不是 scheme://")
    scheme = match.group(1).lower()
    if scheme not in _DEFAULT_PORTS:
        raise _InvalidUrl("协议不是 http 或 https")
    remainder = remainder[match.end() :]

    # authority 到第一个 ``/`` 或 ``?`` 为止（片段已去除）
    cut = len(remainder)
    for sep in ("/", "?"):
        pos = remainder.find(sep)
        if pos >= 0:
            cut = min(cut, pos)
    authority, path_and_query = remainder[:cut], remainder[cut:]

    userinfo_prefix = ""
    hostport = authority
    if "@" in authority:
        userinfo, _, hostport = authority.rpartition("@")
        userinfo_prefix = userinfo + "@"  # 用户信息保持原样

    host, port = _parse_host_port(hostport)
    # (c) 主机名转小写
    host = host.lower()

    # (d) 去除默认端口；空端口（``host:``）等价于未指定端口
    port_suffix = ""
    if port != "":
        if _PORT_RE.fullmatch(port) is None or int(port) > _MAX_PORT:
            raise _InvalidUrl("端口不合法")
        if int(port) != _DEFAULT_PORTS[scheme]:
            port_suffix = ":" + port

    path, has_query, query = path_and_query.partition("?")

    # (e) 路径不是根路径时去除末尾全部 ``/``
    if path != "/":
        path = path.rstrip("/")

    # (b)(f)(g) 查询参数
    new_query = _normalize_query(query, tracking) if has_query else ""
    query_suffix = "?" + new_query if new_query else ""

    result = f"{scheme}://{userinfo_prefix}{host}{port_suffix}{path}{query_suffix}"
    # 非 ASCII 主机名小写化可能使字符数增加；超长结果视为非法，保证幂等
    if len(result) > MAX_URL_LENGTH:
        raise _InvalidUrl(f"规范化结果长度超过 {MAX_URL_LENGTH} 个字符")
    return NormalizedUrl(valid=True, url=result)
