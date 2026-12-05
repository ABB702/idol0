"""已有模型目录校验脚本（任务 7.10；需求 21.1、21.8、21.9）。

对 `models/bge-m3` 与 `models/bge-reranker-v2-m3`（ModelScope 已下载、目录内没有 `.manifest.json`）：
1. 从 ModelScope 拉取清单（只含运行所需白名单文件）；
2. 只读比对每个文件的大小与 SHA-256（复用 `verifier._inspect`，该函数不删除任何文件）；
3. 全部一致才写入 `.manifest.json`；有缺失 / 不一致时不写清单、不删除任何文件，如实报告；
4. 输出两个模型最终的本地模型状态（`detect_state`）。

网络不可用时，该模型标记为"未验证"，不伪造清单。

用法（在 backend 目录下）：uv run python scripts/verify_local_models.py [--models-dir PATH]
退出码：0 = 两个模型都已校验并写入清单（或清单已存在且校验通过）；1 = 存在未通过或未验证的模型。
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001
        pass

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models.manifest import (  # noqa: E402
    MODEL_REPOS,
    DownloadSource,
    ManifestFetchError,
    detect_state,
    fetch_manifest,
    read_manifest,
    scan_local_files,
    write_manifest,
)
from app.models.verifier import CHUNK_SIZE, _inspect, resolve_manifest_path  # noqa: E402

DEFAULT_MODELS_DIR = BACKEND_DIR.parent / "models"


def _readonly_verify(model_dir: Path, manifest) -> tuple[list[str], list[str], list[str]]:
    """只读校验：返回 (通过, 大小或哈希不符, 缺失)。不删除任何文件。"""
    targets = [(f, resolve_manifest_path(model_dir, f.path)) for f in manifest.files]
    outcome = _inspect(targets, None, lambda: False, CHUNK_SIZE)
    return outcome.passed, [name for name, _ in outcome.corrupted], outcome.missing


async def check_model(name: str, models_dir: Path) -> tuple[str, str]:
    """校验单个模型，返回 (最终状态文本, 结论说明)。"""
    model_dir = models_dir / name
    print(f"\n=== {name} ({model_dir}) ===")
    if not model_dir.is_dir():
        return detect_state(None, {}).value, "模型目录不存在"

    try:
        manifest = await fetch_manifest(DownloadSource.MODELSCOPE, name)
    except ManifestFetchError as exc:
        state = detect_state(read_manifest(model_dir), scan_local_files(model_dir)).value
        return state, f"未验证：无法从 ModelScope 获取清单（{exc}）；未写入清单"
    print(f"清单：{len(manifest.files)} 个文件，共 {manifest.total_size / 1024 / 1024:.1f} MB")

    started = time.monotonic()
    passed, corrupted, missing = await asyncio.to_thread(_readonly_verify, model_dir, manifest)
    elapsed = time.monotonic() - started
    for f in manifest.files:
        mark = "OK" if f.path in passed else ("损坏" if f.path in corrupted else "缺失")
        sha = "SHA-256" if f.sha256 else "仅大小"
        print(f"  [{mark}] {f.path} ({f.size} B, {sha})")
    print(f"只读校验耗时 {elapsed:.1f} 秒")

    if corrupted or missing:
        state = detect_state(read_manifest(model_dir), scan_local_files(model_dir)).value
        return state, f"校验未通过：损坏 {corrupted}，缺失 {missing}；未写入清单，未删除任何文件"

    path = write_manifest(model_dir, manifest)
    print(f"已写入清单：{path}")
    state = detect_state(read_manifest(model_dir), scan_local_files(model_dir)).value
    return state, "校验通过，已写入 .manifest.json"


async def main_async(models_dir: Path) -> int:
    results: dict[str, tuple[str, str]] = {}
    for name in MODEL_REPOS:
        results[name] = await check_model(name, models_dir)

    print("\n=== 汇总 ===")
    ok = True
    for name, (state, note) in results.items():
        print(f"{name}: 本地模型状态 = {state}；{note}")
        ok = ok and note.startswith("校验通过")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="校验已有模型目录并写入 .manifest.json")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    args = parser.parse_args()
    return asyncio.run(main_async(args.models_dir))


if __name__ == "__main__":
    raise SystemExit(main())
