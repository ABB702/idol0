"""DeepSeek API Key 的凭据存储（需求 2.3、2.5、2.6）。

通过 ``keyring`` 写入 Windows 凭据管理器（service=``idol0``，username=``deepseek_api_key``）。
keyring 后端可注入（任何带 ``get_password / set_password / delete_password`` 的对象），
测试使用 :class:`InMemoryKeyring`，不会触碰真实凭据管理器。
"""
from __future__ import annotations

from typing import Any, Protocol

from app.redact import mask_api_key

SERVICE_NAME = "idol0"
USERNAME = "deepseek_api_key"


class KeyringLike(Protocol):
    def get_password(self, service_name: str, username: str) -> str | None: ...
    def set_password(self, service_name: str, username: str, password: str) -> None: ...
    def delete_password(self, service_name: str, username: str) -> None: ...


class SecretStoreError(RuntimeError):
    """凭据存储读写失败（不含密钥内容）。"""


class InMemoryKeyring:
    """内存实现，供测试注入。"""

    def __init__(self) -> None:
        self._data: dict[tuple[str, str], str] = {}

    def get_password(self, service_name: str, username: str) -> str | None:
        return self._data.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self._data[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        self._data.pop((service_name, username), None)


def resolve_submitted_key(submitted: str, stored: str | None) -> str:
    """提交值等于已存 Key 的掩码显示值时返回原 Key，否则返回提交值本身（需求 2.6）。

    纯函数，不做长度校验（长度由 schema.apply_update 负责）。
    """
    if stored and submitted == mask_api_key(stored):
        return stored
    return submitted


class SecretStore:
    """API Key 读写。``backend`` 缺省时使用系统 keyring（延迟导入）。"""

    def __init__(self, backend: KeyringLike | None = None) -> None:
        self._backend = backend

    def _kr(self) -> Any:
        if self._backend is None:
            import keyring  # 延迟导入：纯逻辑测试无需加载系统后端

            self._backend = keyring
        return self._backend

    def get_api_key(self) -> str | None:
        """读取已存 Key；不存在或为空返回 ``None``。"""
        try:
            value = self._kr().get_password(SERVICE_NAME, USERNAME)
        except Exception as exc:  # keyring 后端异常类型不一
            raise SecretStoreError(f"读取 API Key 失败：{type(exc).__name__}") from exc
        return value or None

    def set_api_key(self, key: str) -> None:
        try:
            self._kr().set_password(SERVICE_NAME, USERNAME, key)
        except Exception as exc:
            raise SecretStoreError(f"保存 API Key 失败：{type(exc).__name__}") from exc

    def delete_api_key(self) -> None:
        """删除已存 Key；本来就不存在时静默。"""
        try:
            self._kr().delete_password(SERVICE_NAME, USERNAME)
        except Exception as exc:
            if type(exc).__name__ == "PasswordDeleteError":
                return
            raise SecretStoreError(f"删除 API Key 失败：{type(exc).__name__}") from exc

    def masked_api_key(self) -> str:
        """已存 Key 的掩码显示值；未配置返回空串。"""
        key = self.get_api_key()
        return mask_api_key(key) if key else ""

    def save_submitted(self, submitted: str) -> str:
        """保存界面提交的值并返回最终生效的 Key。

        提交值等于当前掩码显示值时不写入、保留原 Key（需求 2.6）。
        """
        stored = self.get_api_key()
        final = resolve_submitted_key(submitted, stored)
        if final != stored:
            self.set_api_key(final)
        return final
