"""设置校验与 API Key 存储的单元测试（需求 2.x、7.5、9.8、12.3、22.11）。"""
from __future__ import annotations

import pytest

from app.settings.schema import Settings, apply_update
from app.settings.secrets import (
    SERVICE_NAME,
    USERNAME,
    InMemoryKeyring,
    SecretStore,
    resolve_submitted_key,
)

KEY = "sk-abcdef123456"


def _base() -> Settings:
    new, errs = apply_update(Settings(), {"deepseek": {"api_key": KEY}})
    assert errs == []
    return new


def _fields(errs) -> set[str]:
    return {e.field for e in errs}


def test_defaults():
    s = Settings()
    assert (s.chunking.parent_max, s.chunking.child_max, s.chunking.overlap) == (1500, 300, 50)
    assert (s.retrieval.top_n, s.retrieval.top_k, s.retrieval.rerank_threshold) == (20, 5, None)
    assert s.retrieval.context_char_budget == 30000
    assert s.cleaning.similarity_threshold == 0.90
    assert "spm" in s.cleaning.tracking_params
    assert s.schedule.time == "09:00"
    assert s.initial_build.sites["docs.langchain.com"].max_pages == 200
    assert s.initial_build.sites["docs.langchain.com"].path_keywords == ("langchain", "langgraph")
    assert s.initial_build.sites["cn.vuejs.org"].max_pages == 500
    assert s.initial_build.sites["cn.vuejs.org"].max_depth == 5


def test_missing_api_key_is_required():
    _, errs = apply_update(Settings(), {})
    assert _fields(errs) == {"deepseek.api_key"}


def test_valid_update_roundtrips_through_storage():
    new, errs = apply_update(_base(), {
        "chunking": {"parent_max": 2000, "child_max": 400, "overlap": 200},
        "retrieval": {"top_n": 100, "top_k": 20, "rerank_threshold": 0.3},
        "cleaning": {"similarity_threshold": 0.75, "noise_phrases": [" 广告 "], "tracking_params": ["spm", "from"]},
        "schedule": {"time": "23:59"},
        "ui": {"debug_display": True},
        "initial_build": {"sites": {"docs.langchain.com": {"max_pages": 1, "path_keywords": []}}},
    })
    assert errs == []
    assert new.cleaning.noise_phrases == ("广告",)
    assert Settings.from_storage_dict(new.to_storage_dict(), api_key=KEY) == new
    assert KEY not in str(new.to_storage_dict())
    assert new.to_public_dict()["deepseek"]["api_key"] == "********3456"


def test_all_violations_reported_and_state_unchanged():
    cur = _base()
    bad = {
        "deepseek": {"api_key": "x" * 257, "base_url": "ftp://a.b", "model": "  "},
        "chunking": {"parent_max": 499, "child_max": 99, "overlap": -1},
        "retrieval": {"top_n": 0, "top_k": 21, "rerank_threshold": 1.5},
        "cleaning": {"similarity_threshold": 0.955, "noise_phrases": [""], "tracking_params": ["a" * 65]},
        "schedule": {"time": "24:00"},
        "ui": {"debug_display": "yes"},
        "initial_build": {"sites": {"docs.langchain.com": {"max_pages": 201, "max_depth": 11}}},
    }
    new, errs = apply_update(cur, bad)
    assert new is cur
    assert _fields(errs) >= {
        "deepseek.api_key", "deepseek.base_url", "deepseek.model",
        "chunking.parent_max", "chunking.child_max", "chunking.overlap",
        "retrieval.top_n", "retrieval.top_k", "retrieval.rerank_threshold",
        "cleaning.similarity_threshold", "cleaning.noise_phrases[0]", "cleaning.tracking_params[0]",
        "schedule.time", "ui.debug_display",
        "initial_build.sites[docs.langchain.com].max_pages",
        "initial_build.sites[docs.langchain.com].max_depth",
    }


@pytest.mark.parametrize("child,parent,overlap,ok", [
    (300, 300, 0, False),   # child 必须小于 parent
    (299, 300, 0, False),   # parent 低于 500，范围违规
    (500, 500, 0, False),
    (400, 500, 200, True),
    (400, 500, 201, False),  # 重叠超过 child 的 50%
    (101, 500, 50, True),
    (101, 500, 51, False),
])
def test_chunking_relations(child, parent, overlap, ok):
    _, errs = apply_update(_base(), {"chunking": {"parent_max": parent, "child_max": child, "overlap": overlap}})
    assert (errs == []) is ok


def test_child_not_less_than_parent_reports_child_max():
    _, errs = apply_update(_base(), {"chunking": {"parent_max": 500, "child_max": 500, "overlap": 0}})
    assert _fields(errs) == {"chunking.child_max"}


@pytest.mark.parametrize("url,ok", [
    ("http://localhost:8080/v1", True), ("https://api.deepseek.com", True),
    ("api.deepseek.com", False), ("ftp://x.y", False), ("https://", False), ("http://a b", False),
    ("https://a.b:99999", False), ("h" * 2049, False),
])
def test_base_url(url, ok):
    _, errs = apply_update(_base(), {"deepseek": {"base_url": url}})
    assert (errs == []) is ok


@pytest.mark.parametrize("v,ok", [
    (0.5, True), (1, True), (1.0, True), (0.9, True), (0.49, False), (1.01, False),
    (0.905, False), ("0.9", False), (True, False), (float("nan"), False),
])
def test_similarity_threshold(v, ok):
    _, errs = apply_update(_base(), {"cleaning": {"similarity_threshold": v}})
    assert (errs == []) is ok


@pytest.mark.parametrize("v,ok", [(1, True), (100, True), (0, False), (101, False), (1.5, False), (True, False)])
def test_top_n_integer_only(v, ok):
    _, errs = apply_update(_base(), {"retrieval": {"top_n": v}})
    assert (errs == []) is ok


def test_list_limits():
    cur = _base()
    assert apply_update(cur, {"cleaning": {"noise_phrases": ["a"] * 200}})[1] == []
    assert _fields(apply_update(cur, {"cleaning": {"noise_phrases": ["a"] * 201}})[1]) == {"cleaning.noise_phrases"}
    assert _fields(apply_update(cur, {"cleaning": {"noise_phrases": ["   "]}})[1]) == {"cleaning.noise_phrases[0]"}
    assert apply_update(cur, {"cleaning": {"noise_phrases": ["a" * 100]}})[1] == []
    assert apply_update(cur, {"cleaning": {"noise_phrases": ["a" * 101]}})[1] != []
    assert apply_update(cur, {"cleaning": {"tracking_params": ["a"] * 100}})[1] == []
    assert apply_update(cur, {"cleaning": {"tracking_params": ["a"] * 101}})[1] != []
    site = lambda kw: {"initial_build": {"sites": {"cn.vuejs.org": {"path_keywords": kw}}}}  # noqa: E731
    assert apply_update(cur, site(["k"] * 20))[1] == []
    assert apply_update(cur, site(["k"] * 21))[1] != []
    assert apply_update(cur, site(["k" * 65]))[1] != []


def test_site_max_pages_ranges():
    cur = _base()
    ok = lambda host, n: apply_update(cur, {"initial_build": {"sites": {host: {"max_pages": n}}}})[1] == []  # noqa: E731
    assert ok("docs.langchain.com", 200) and not ok("docs.langchain.com", 201)
    assert ok("cn.vuejs.org", 5000) and not ok("cn.vuejs.org", 5001) and not ok("cn.vuejs.org", 0)


@pytest.mark.parametrize("t,ok", [("00:00", True), ("09:05", True), ("23:59", True),
                                   ("24:00", False), ("12:60", False), ("9:00", False), ("09:00 ", False), ("٠٩:٠٠", False)])
def test_schedule_time(t, ok):
    _, errs = apply_update(_base(), {"schedule": {"time": t}})
    assert (errs == []) is ok


def test_unknown_fields_rejected():
    _, errs = apply_update(_base(), {"foo": 1, "chunking": {"bar": 2}, "initial_build": {"sites": {"x.com": {}}}})
    assert _fields(errs) == {"foo", "chunking.bar", "initial_build.sites[x.com]"}


def test_masked_key_keeps_original_and_new_key_replaces():
    cur = _base()
    new, errs = apply_update(cur, {"deepseek": {"api_key": "********3456"}})
    assert errs == [] and new.deepseek.api_key == KEY
    new, errs = apply_update(cur, {"deepseek": {"api_key": "  sk-new-key  "}})
    assert errs == [] and new.deepseek.api_key == "sk-new-key"
    assert apply_update(cur, {"deepseek": {"api_key": ""}})[1] != []


def test_short_key_mask_is_eight_stars():
    new, _ = apply_update(Settings(), {"deepseek": {"api_key": "abcd"}})
    assert new.to_public_dict()["deepseek"]["api_key"] == "********"
    again, errs = apply_update(new, {"deepseek": {"api_key": "********"}})
    assert errs == [] and again.deepseek.api_key == "abcd"


# ---------------------------------------------------------------- secrets

def test_secret_store_uses_injected_backend():
    kr = InMemoryKeyring()
    store = SecretStore(kr)
    assert store.get_api_key() is None and store.masked_api_key() == ""
    store.set_api_key(KEY)
    assert kr.get_password(SERVICE_NAME, USERNAME) == KEY
    assert (SERVICE_NAME, USERNAME) == ("idol0", "deepseek_api_key")
    assert store.masked_api_key() == "********3456"
    assert store.save_submitted("********3456") == KEY
    assert store.save_submitted("sk-other-9999") == "sk-other-9999"
    assert store.get_api_key() == "sk-other-9999"
    store.delete_api_key()
    store.delete_api_key()  # 重复删除不报错
    assert store.get_api_key() is None


def test_resolve_submitted_key():
    assert resolve_submitted_key("********3456", KEY) == KEY
    assert resolve_submitted_key("********3456", None) == "********3456"
    assert resolve_submitted_key("new", KEY) == "new"
