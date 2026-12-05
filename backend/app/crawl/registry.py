"""适配器注册表（任务 12.24）：集中创建并按 ``site_key`` 查找站点适配器。

- 每日更新：美团技术团队、腾讯云开发者社区、掘金、头条指定账号四个适配器（共用一个 ``Crawler``，
  因而共用 robots 缓存与按主机限速）；
- 首次构建：5 个官方文档站使用通用 ``DocsSiteAdapter``，按入口主机名（``SITE_SPECS`` 的键）创建。

头条适配器依赖 Playwright 浏览器，构造时不启动浏览器（首次使用才渲染），因此创建注册表是廉价的。
``discover_candidates`` 把同一主题下各适配器的候选按轮转方式合并（避免单个站点占满上限），
适配器内部抓取失败不会抛出，而是记录在其 ``last_errors`` 中，这里一并汇总返回，供调用方记入轨迹。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

from app.crawl.adapters.base import Candidate, FetchError, SourceAdapter
from app.crawl.adapters.docs import DocsSiteAdapter
from app.crawl.adapters.juejin import JuejinAdapter
from app.crawl.adapters.meituan import MeituanAdapter
from app.crawl.adapters.tencent import TencentAdapter
from app.crawl.adapters.toutiao import ToutiaoAdapter
from app.crawl.crawler import Crawler
from app.settings.schema import SITE_SPECS

logger = logging.getLogger(__name__)

__all__ = ["AdapterRegistry", "DiscoveryResult"]


@dataclass(slots=True)
class DiscoveryResult:
    candidates: list[Candidate] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)  # 各适配器发现过程中的失败说明


class AdapterRegistry:
    def __init__(self, crawler: Crawler | None = None) -> None:
        self._owns_crawler = crawler is None
        self.crawler = crawler if crawler is not None else Crawler()
        self._daily: dict[str, SourceAdapter] = {}
        self._docs: dict[str, SourceAdapter] = {}
        self._built = False

    def _build_daily(self) -> None:
        if self._built:
            return
        for adapter in (
            MeituanAdapter(self.crawler),
            TencentAdapter(self.crawler),
            JuejinAdapter(self.crawler),
            ToutiaoAdapter(self.crawler),
        ):
            self._daily[adapter.site_key] = adapter  # type: ignore[assignment]
        self._built = True

    def daily_adapters(self) -> list[SourceAdapter]:
        self._build_daily()
        return list(self._daily.values())

    def adapter_for(self, site_key: str) -> SourceAdapter:
        """按 ``site_key`` 取适配器：每日白名单站点，或首次构建的文档站（按入口主机名）。"""
        self._build_daily()
        if site_key in self._daily:
            return self._daily[site_key]
        if site_key in SITE_SPECS:
            if site_key not in self._docs:
                self._docs[site_key] = DocsSiteAdapter(self.crawler, site_key)
            return self._docs[site_key]
        raise KeyError(f"没有为站点注册适配器：{site_key}")

    async def discover_candidates(self, topic: str, limit: int) -> DiscoveryResult:
        """并发调用各每日适配器发现 ``topic`` 的候选，轮转合并后截断到 ``limit`` 篇。"""
        result = DiscoveryResult()
        adapters = self.daily_adapters()

        async def one(adapter: SourceAdapter) -> list[Candidate]:
            try:
                found = await adapter.discover(topic, [], limit)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - 单个站点发现失败不影响其他站点
                logger.warning("站点 %s 候选发现失败：%s: %s", adapter.site_key, type(exc).__name__, exc)
                result.errors.append(f"{adapter.site_key}：{type(exc).__name__}: {exc}")
                return []
            for err in getattr(adapter, "last_errors", []) or []:
                if isinstance(err, FetchError):
                    result.errors.append(f"{adapter.site_key}：{err.reason}")
            return found

        lists = await asyncio.gather(*(one(a) for a in adapters))
        seen: set[str] = set()
        index = 0
        while len(result.candidates) < limit and any(index < len(lst) for lst in lists):
            for lst in lists:
                if index < len(lst) and lst[index].url not in seen and len(result.candidates) < limit:
                    seen.add(lst[index].url)
                    result.candidates.append(lst[index])
            index += 1
        return result

    async def aclose(self) -> None:
        for adapter in [*self._daily.values(), *self._docs.values()]:
            closer = getattr(adapter, "aclose", None)
            if closer is not None:
                try:
                    await closer()
                except Exception:  # noqa: BLE001
                    logger.warning("关闭适配器 %s 失败", adapter.site_key, exc_info=True)
        if self._owns_crawler:
            await self.crawler.aclose()
