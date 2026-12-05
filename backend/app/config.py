"""后端运行配置：只从环境变量读取，由 Electron 主进程在启动子进程时传入。

环境变量：
- IDOL0_API_TOKEN   本次启动的随机 Bearer token（必填，缺失则拒绝启动，不会退化为"无鉴权"）
- IDOL0_DB_DSN      PostgreSQL 连接串（可选；数据库相关任务使用，缺失时为 None）
- IDOL0_DATA_DIR    数据目录（日志、临时文件）；默认 ``~/.idol0``
- IDOL0_MODELS_DIR  本地模型目录；默认 ``<仓库>/models``
- IDOL0_CORS_ORIGINS  可选，逗号分隔的额外 CORS 来源（仅用于开发调试）
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

VERSION = "0.1.0"

ENV_API_TOKEN = "IDOL0_API_TOKEN"
ENV_DB_DSN = "IDOL0_DB_DSN"
ENV_DATA_DIR = "IDOL0_DATA_DIR"
ENV_MODELS_DIR = "IDOL0_MODELS_DIR"
ENV_CORS_ORIGINS = "IDOL0_CORS_ORIGINS"

# backend/app/config.py -> 仓库根目录
_REPO_ROOT = Path(__file__).resolve().parents[2]

# 渲染进程来源：开发时为 Vite 地址，生产为 app:// 或 file://（file:// 页面的 Origin 为字符串 "null"）
DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "null",
)
# app://<任意主机名>，例如 app://. 或 app://idol0
CORS_ORIGIN_REGEX = r"^app://[A-Za-z0-9._-]*$"


class ConfigError(RuntimeError):
    """配置缺失或非法。"""


@dataclass(frozen=True)
class AppConfig:
    api_token: str = field(repr=False)  # 不进入 repr，避免被日志意外打印
    db_dsn: str | None = field(default=None, repr=False)  # DSN 含密码，同样不进入 repr
    data_dir: Path = Path.home() / ".idol0"
    models_dir: Path = _REPO_ROOT / "models"
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    cors_origin_regex: str = CORS_ORIGIN_REGEX


def load_config(env: Mapping[str, str] | None = None) -> AppConfig:
    """从环境变量构造配置。``env`` 缺省为 ``os.environ``（测试可注入）。"""
    env = os.environ if env is None else env

    token = env.get(ENV_API_TOKEN, "")
    if not token.strip():
        raise ConfigError(f"环境变量 {ENV_API_TOKEN} 未设置或为空，拒绝启动")

    dsn = env.get(ENV_DB_DSN) or None
    data_dir = Path(env[ENV_DATA_DIR]) if env.get(ENV_DATA_DIR) else Path.home() / ".idol0"
    models_dir = Path(env[ENV_MODELS_DIR]) if env.get(ENV_MODELS_DIR) else _REPO_ROOT / "models"

    extra = tuple(o.strip() for o in env.get(ENV_CORS_ORIGINS, "").split(",") if o.strip())
    origins = DEFAULT_CORS_ORIGINS + tuple(o for o in extra if o not in DEFAULT_CORS_ORIGINS)

    return AppConfig(
        api_token=token,
        db_dsn=dsn,
        data_dir=data_dir,
        models_dir=models_dir,
        cors_origins=origins,
    )
