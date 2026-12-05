"""属性测试：API Key 掩码与"未修改则保留"（Property 2）。

**Validates: Requirements 2.5, 2.6**
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from app.redact import mask_api_key
from app.settings.secrets import (
    SERVICE_NAME,
    USERNAME,
    InMemoryKeyring,
    SecretStore,
    resolve_submitted_key,
)

# 任意 Unicode 字符串（含空串、短串、含 ``*`` 的串），排除代理项以便可编码
_keys = st.text(st.characters(blacklist_categories=("Cs",)), max_size=80)
# 已保存的 Key 必须非空（空值视为未配置）
_stored_keys = _keys.filter(bool)


# Feature: knowledge-agent-app, Property 2: API Key 掩码与"未修改则保留"
@settings(max_examples=200)
@given(key=_keys)
def test_mask_is_eight_stars_plus_last_four(key: str) -> None:
    masked = mask_api_key(key)
    if len(key) <= 4:
        assert masked == "*" * 8
    else:
        assert masked == "*" * 8 + key[-4:]
        assert len(masked) == 12
        # 掩码不含明文前缀部分（除末 4 位外的字符不会泄露）
        assert masked[:8] == "*" * 8
        assert masked[8:] == key[-4:]


# Feature: knowledge-agent-app, Property 2: API Key 掩码与"未修改则保留"
@settings(max_examples=200)
@given(prefix=st.text(st.characters(blacklist_categories=("Cs",), blacklist_characters="*"), min_size=1, max_size=40),
       tail=st.text(st.characters(blacklist_categories=("Cs",), blacklist_characters="*"), min_size=4, max_size=4))
def test_mask_does_not_contain_plaintext_prefix(prefix: str, tail: str) -> None:
    key = prefix + tail
    masked = mask_api_key(key)
    # 前缀不含 ``*``，且掩码前 8 位全为 ``*``，故前缀字符只可能出现在末 4 位中
    assert masked[:8] == "*" * 8
    assert masked[8:] == tail
    if len(prefix) > 4:
        assert prefix not in masked


# Feature: knowledge-agent-app, Property 2: API Key 掩码与"未修改则保留"
@settings(max_examples=200)
@given(stored=_stored_keys)
def test_submitting_mask_keeps_stored_key_and_does_not_write(stored: str) -> None:
    backend = InMemoryKeyring()
    backend.set_password(SERVICE_NAME, USERNAME, stored)
    writes: list[str] = []
    original_set = backend.set_password

    def spy(service: str, username: str, password: str) -> None:
        writes.append(password)
        original_set(service, username, password)

    backend.set_password = spy  # type: ignore[method-assign]
    store = SecretStore(backend)

    submitted = store.masked_api_key()
    assert submitted == mask_api_key(stored)
    assert resolve_submitted_key(submitted, stored) == stored

    final = store.save_submitted(submitted)
    assert final == stored
    assert store.get_api_key() == stored
    assert writes == []


# Feature: knowledge-agent-app, Property 2: API Key 掩码与"未修改则保留"
@settings(max_examples=200)
@given(stored=_stored_keys, submitted=_stored_keys)
def test_submitting_other_value_replaces_stored_key(stored: str, submitted: str) -> None:
    if submitted == mask_api_key(stored):
        # 恰为掩码的情形由上一个属性覆盖
        return
    store = SecretStore(InMemoryKeyring())
    store.set_api_key(stored)

    assert resolve_submitted_key(submitted, stored) == submitted
    final = store.save_submitted(submitted)
    assert final == submitted
    assert store.get_api_key() == submitted


# Feature: knowledge-agent-app, Property 2: API Key 掩码与"未修改则保留"
@settings(max_examples=100)
@given(submitted=_stored_keys)
def test_first_save_without_stored_key_writes_submitted(submitted: str) -> None:
    store = SecretStore(InMemoryKeyring())
    assert store.get_api_key() is None
    assert store.masked_api_key() == ""

    assert resolve_submitted_key(submitted, None) == submitted
    assert store.save_submitted(submitted) == submitted
    assert store.get_api_key() == submitted
