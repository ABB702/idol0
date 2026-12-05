"""首次构建链接过滤（需求 12.2、12.3；设计「首次构建链接过滤」与 Property 29）。

``accept_link(url, site_cfg, is_entry)`` 为真当且仅当：

(a) 协议与主机（含非默认端口）与入口 URL 相同；
(b) ``path.rstrip("/") + "/"`` 以路径前缀开头（避免 ``/zh/docs/latest`` 与前缀
    ``/zh/docs/latest/`` 的尾斜杠不一致）；
(c) 关键字列表为空，或路径小写后包含至少 1 个关键字（关键字也小写比较）；
    入口 URL 本身（``is_entry=True``）不受 (c) 限制，但仍须满足 (a)(b)。

不满足的链接由调用方丢弃，且不计入抓取页面数。最大页数与深度只作为配置携带，
本模块不执行限制，由构建队列处理。

默认值直接取自 ``app.settings.schema`` 的 ``INITIAL_SITES`` 与 ``default_site_settings``，
不另行定义常量。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

from app.content.url_norm import normalize_url
from app.settings.schema import (
    INITIAL_SITES,
    SiteBuildSettings,
    SiteSpec,
    default_site_settings,
)


@dataclass(frozen=True, slots=True)
class SiteLinkConfig:
    """单个入口站点的链接过滤与抓取上限配置。"""

    entry_url: str
    path_prefix: str
    path_keywords: tuple[str, ...]
    max_depth: int
    max_pages: int

    @classmethod
    def from_spec(cls, spec: SiteSpec, settings: SiteBuildSettings | None = None) -> SiteLinkConfig:
        """由入口站点规格构造；``settings`` 为用户保存的配置，缺省取默认值。"""
        s = settings if settings is not None else default_site_settings(spec)
        return cls(
            entry_url=spec.entry_url,
            path_prefix=s.path_prefix,
            path_keywords=tuple(s.path_keywords),
            max_depth=s.max_depth,
            max_pages=s.max_pages,
        )


DEFAULT_SITE_CONFIGS: Mapping[str, SiteLinkConfig] = {
    spec.key: SiteLinkConfig.from_spec(spec) for spec in INITIAL_SITES
}
"""5 个入口站点（按主机名）的默认配置。"""


def default_site_config(host: str) -> SiteLinkConfig:
    """按主机名取默认配置；未知主机抛 ``KeyError``。"""
    return DEFAULT_SITE_CONFIGS[host]


def site_configs_from_settings(sites: Mapping[str, SiteBuildSettings]) -> dict[str, SiteLinkConfig]:
    """把已保存的 ``initial_build.sites`` 转为链接过滤配置；缺失的站点回退默认值。"""
    return {
        spec.key: SiteLinkConfig.from_spec(spec, sites.get(spec.key)) for spec in INITIAL_SITES
    }


def _resolve_dot_segments(path: str) -> str:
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


def _origin_and_path(url: str) -> tuple[str, str, str] | None:
    """返回 (协议, 主机[:端口], 路径)；无法解析返回 None。路径已消解点段。"""
    norm = normalize_url(url)
    if not norm.valid or norm.url is None:
        return None
    parts = urlsplit(norm.url)
    if not parts.netloc:
        return None
    path = _resolve_dot_segments(parts.path or "/")
    return parts.scheme, parts.netloc.lower(), path


def accept_link(url: str, site_cfg: SiteLinkConfig, is_entry: bool = False) -> bool:
    """链接是否应纳入该入口站点的首次构建抓取（需求 12.2）。永不抛异常。"""
    try:
        target = _origin_and_path(url)
        entry = _origin_and_path(site_cfg.entry_url)
        if target is None or entry is None:
            return False
        scheme, netloc, path = target
        if (scheme, netloc) != (entry[0], entry[1]):
            return False
        if not (path.rstrip("/") + "/").startswith(site_cfg.path_prefix):
            return False
        if is_entry:
            return True
        keywords = [k.lower() for k in site_cfg.path_keywords if k]
        if not keywords:
            return True
        lowered = path.lower()
        return any(k in lowered for k in keywords)
    except Exception:  # noqa: BLE001
        return False


__all__ = [
    "DEFAULT_SITE_CONFIGS",
    "SiteLinkConfig",
    "accept_link",
    "default_site_config",
    "site_configs_from_settings",
]
