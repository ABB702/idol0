"""每日白名单匹配（需求 14.1、14.2；设计「白名单匹配」与 Property 28）。

白名单站点（知乎与 CSDN 已按确认的方案移除，不得加入）：

- 社区：``juejin.cn``、``cloud.tencent.com/developer``
- 技术团队：``tech.meituan.com``、``web.toutiao.com`` 指定账号

匹配规则：

1. URL 先经 ``normalize_url`` 规范化；无法解析或协议不是 http / https 的 URL 一律不匹配，不抛异常。
2. 主机名等于白名单域名，或以 ``"." + 域名`` 结尾。``evil-juejin.cn``、``juejin.cn.evil.com`` 不匹配。
3. 白名单条目带路径时，URL 路径须以该路径为前缀，且按路径段边界匹配：
   ``/developer`` 与 ``/developer/x`` 匹配，``/developers`` 不匹配。
4. ``web.toutiao.com`` 额外要求文章归属账号 token 等于白名单 token。文章 URL 本身不带账号信息，
   因此归属账号由调用方（头条适配器）通过 ``account_token`` 传入；用户页 URL
   （``/c/user/token/<token>/``）自带 token，此时以 URL 中的 token 为准。
   两处同时出现时必须都等于白名单 token；两处都没有时不匹配。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from app.content.url_norm import normalize_url

COMMUNITY = "社区"
TECH_TEAM = "技术团队"

TOUTIAO_HOST = "web.toutiao.com"
TOUTIAO_ACCOUNT_TOKEN = "MS4wLjABAAAAVKlHQZBJGZmdsWK7YD2J35tCaIoSsZnMTKNkAzw6qEE"
"""白名单中头条指定账号的 token（requirements.md Glossary「每日白名单」）。"""

_TOUTIAO_USER_PATH_RE = re.compile(r"^/c/user/token/([^/]+)(?:/|$)")


@dataclass(frozen=True, slots=True)
class WhitelistEntry:
    """一条白名单条目。``key`` 形如 ``juejin.cn`` 或 ``cloud.tencent.com/developer``。"""

    key: str
    domain: str
    category: str
    path_prefix: str = ""  # 空串表示不限路径；否则形如 "/developer"（无尾斜杠）
    account_token: str | None = None  # 仅 web.toutiao.com 使用


WHITELIST: tuple[WhitelistEntry, ...] = (
    WhitelistEntry("juejin.cn", "juejin.cn", COMMUNITY),
    WhitelistEntry("cloud.tencent.com/developer", "cloud.tencent.com", COMMUNITY, "/developer"),
    WhitelistEntry("tech.meituan.com", "tech.meituan.com", TECH_TEAM),
    WhitelistEntry("web.toutiao.com", TOUTIAO_HOST, TECH_TEAM, account_token=TOUTIAO_ACCOUNT_TOKEN),
)

WHITELIST_BY_KEY: dict[str, WhitelistEntry] = {e.key: e for e in WHITELIST}


@dataclass(frozen=True, slots=True)
class WhitelistMatch:
    """白名单命中详情。``url`` 为规范化后的 URL。"""

    site_key: str
    category: str
    host: str
    url: str
    entry: WhitelistEntry


def _resolve_dot_segments(path: str) -> str:
    """消解 ``.`` 与 ``..`` 路径段，防止 ``/developer/../x`` 借前缀越界。"""
    if "." not in path:
        return path
    out: list[str] = []
    for seg in path.split("/")[1:]:
        if seg == ".":
            continue
        if seg == "..":
            if out:
                out.pop()
            continue
        out.append(seg)
    return "/" + "/".join(out)


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def _path_matches(path: str, prefix: str) -> bool:
    if not prefix:
        return True
    # 规范化后路径末尾无 "/"（根路径除外）；按路径段边界匹配
    return path == prefix or path.startswith(prefix + "/")


def _toutiao_token_ok(path: str, account_token: str | None, expected: str | None) -> bool:
    if expected is None:
        return True
    tokens: list[str] = []
    m = _TOUTIAO_USER_PATH_RE.match(path)
    if m is not None:
        tokens.append(m.group(1))
    if account_token is not None:
        tokens.append(account_token)
    return bool(tokens) and all(t == expected for t in tokens)


def match_whitelist(url: str, account_token: str | None = None) -> WhitelistMatch | None:
    """返回 URL 命中的白名单条目详情；不属于白名单（含无法解析）时返回 None。永不抛异常。"""
    try:
        norm = normalize_url(url)
        if not norm.valid or norm.url is None:
            return None
        parts = urlsplit(norm.url)
        host = parts.hostname
        if parts.scheme not in ("http", "https") or not host:
            return None
        path = _resolve_dot_segments(parts.path or "/")
        if path != "/":
            path = path.rstrip("/")
        for entry in WHITELIST:
            if not _host_matches(host, entry.domain):
                continue
            if not _path_matches(path, entry.path_prefix):
                continue
            if not _toutiao_token_ok(path, account_token, entry.account_token):
                continue
            return WhitelistMatch(entry.key, entry.category, host, norm.url, entry)
    except Exception:  # noqa: BLE001 - 无法解析的 URL 返回不匹配，不抛异常
        return None
    return None


def is_whitelisted(url: str, account_token: str | None = None) -> bool:
    """URL 是否属于每日白名单（需求 14.1、14.2）。

    ``account_token`` 仅对 ``web.toutiao.com`` 有意义：文章归属账号的 token。
    """
    return match_whitelist(url, account_token) is not None
