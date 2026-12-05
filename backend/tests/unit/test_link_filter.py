"""首次构建链接过滤单元测试（需求 12.2、12.3）。"""

from __future__ import annotations

import pytest

from app.crawl.link_filter import (
    DEFAULT_SITE_CONFIGS,
    SiteLinkConfig,
    accept_link,
    default_site_config,
    site_configs_from_settings,
)
from app.settings.schema import DEFAULT_MAX_DEPTH, INITIAL_SITES


def test_default_configs_match_requirements() -> None:
    assert set(DEFAULT_SITE_CONFIGS) == {
        "cn.vuejs.org",
        "reactjs.p2hp.com",
        "www.electronjs.org",
        "uniapp.dcloud.net.cn",
        "docs.langchain.com",
    }
    prefixes = {h: c.path_prefix for h, c in DEFAULT_SITE_CONFIGS.items()}
    assert prefixes == {
        "cn.vuejs.org": "/guide/",
        "reactjs.p2hp.com": "/docs/",
        "www.electronjs.org": "/zh/docs/latest/",
        "uniapp.dcloud.net.cn": "/",
        "docs.langchain.com": "/",
    }
    for host, cfg in DEFAULT_SITE_CONFIGS.items():
        assert cfg.max_depth == DEFAULT_MAX_DEPTH == 5
        if host == "docs.langchain.com":
            assert cfg.path_keywords == ("langchain", "langgraph")
            assert cfg.max_pages == 200
        else:
            assert cfg.path_keywords == ()
            assert cfg.max_pages == 500
    assert len(INITIAL_SITES) == 5


def test_entry_urls_accepted_as_entry() -> None:
    for cfg in DEFAULT_SITE_CONFIGS.values():
        assert accept_link(cfg.entry_url, cfg, is_entry=True)


def test_electron_entry_without_trailing_slash_matches_prefix() -> None:
    cfg = default_site_config("www.electronjs.org")
    assert accept_link("https://www.electronjs.org/zh/docs/latest", cfg)
    assert accept_link("https://www.electronjs.org/zh/docs/latest/api/app", cfg)
    assert not accept_link("https://www.electronjs.org/zh/docs/latestx", cfg)
    assert not accept_link("https://www.electronjs.org/docs/latest/api", cfg)


def test_protocol_and_host_must_match_entry() -> None:
    cfg = default_site_config("cn.vuejs.org")
    assert accept_link("https://cn.vuejs.org/guide/introduction.html#a", cfg)
    assert not accept_link("http://cn.vuejs.org/guide/introduction.html", cfg)
    assert not accept_link("https://vuejs.org/guide/introduction.html", cfg)
    assert not accept_link("https://cn.vuejs.org.evil.com/guide/a", cfg)
    assert not accept_link("https://cn.vuejs.org:8443/guide/a", cfg)
    assert not accept_link("https://cn.vuejs.org/api/a", cfg)
    assert not accept_link("https://cn.vuejs.org/guide/../api/a", cfg)


@pytest.mark.parametrize("bad", ["", "not a url", "mailto:a@b.c", "javascript:void(0)", "ftp://cn.vuejs.org/guide/"])
def test_invalid_urls_rejected(bad: str) -> None:
    assert accept_link(bad, default_site_config("cn.vuejs.org")) is False
    assert accept_link(bad, default_site_config("cn.vuejs.org"), is_entry=True) is False


def test_keywords_case_insensitive_and_entry_exempt() -> None:
    cfg = default_site_config("docs.langchain.com")
    assert accept_link("https://docs.langchain.com/oss/python/LangChain/overview", cfg)
    assert accept_link("https://docs.langchain.com/oss/langgraph/x", cfg)
    assert not accept_link("https://docs.langchain.com/oss/python/other", cfg)
    # 入口 URL "/" 本身不含关键字，但不受关键字条件限制
    assert not accept_link("https://docs.langchain.com/", cfg)
    assert accept_link("https://docs.langchain.com/", cfg, is_entry=True)
    # 关键字只看路径，不看查询串
    assert not accept_link("https://docs.langchain.com/oss/other?q=langchain", cfg)


def test_entry_still_requires_prefix_and_host() -> None:
    cfg = default_site_config("cn.vuejs.org")
    assert not accept_link("https://cn.vuejs.org/api/x", cfg, is_entry=True)
    assert not accept_link("https://other.org/guide/x", cfg, is_entry=True)


def test_from_settings_uses_saved_values() -> None:
    from dataclasses import replace

    from app.settings.schema import SITE_SPECS, default_site_settings

    host = "cn.vuejs.org"
    saved = replace(default_site_settings(SITE_SPECS[host]), path_prefix="/api/", path_keywords=("ref",))
    cfgs = site_configs_from_settings({host: saved})
    assert isinstance(cfgs[host], SiteLinkConfig)
    assert accept_link("https://cn.vuejs.org/api/reactivity-ref", cfgs[host])
    assert not accept_link("https://cn.vuejs.org/api/other", cfgs[host])
    # 未保存的站点回退默认值
    assert cfgs["reactjs.p2hp.com"] == DEFAULT_SITE_CONFIGS["reactjs.p2hp.com"]
