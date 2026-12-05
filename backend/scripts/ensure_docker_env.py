"""确保 docker/.env 存在；不存在时生成随机数据库密码并写入。

仅使用标准库，不依赖 backend 虚拟环境。密码不会打印到输出。
用法：python backend/scripts/ensure_docker_env.py [--env-file PATH]
"""
from __future__ import annotations

import argparse
import os
import secrets
import sys
from pathlib import Path

DEFAULT_ENV_FILE = Path(__file__).resolve().parents[2] / "docker" / ".env"


def ensure_env_file(path: Path) -> bool:
    """文件不存在时创建并返回 True；已存在则不改动并返回 False。"""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    password = secrets.token_urlsafe(32)  # 仅含 A-Za-z0-9_-，可安全用于 DSN 与 compose
    # 独占创建，避免并发时覆盖已有密码
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"POSTGRES_PASSWORD={password}\n")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    args = parser.parse_args(argv)
    try:
        created = ensure_env_file(args.env_file)
    except FileExistsError:
        created = False
    except OSError as exc:
        print(f"无法写入 {args.env_file}: {exc.strerror}", file=sys.stderr)
        return 1
    print(f"{'已创建' if created else '已存在'}: {args.env_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
