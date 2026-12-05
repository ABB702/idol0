"""模型加载 / 推理自检脚本（任务 7.11；需求 2.13、2.14、21.10、21.11；风险 R1）。

通过 Model_Manager 加载 bge-m3 与 bge-reranker-v2-m3：

- 嵌入模型：校验输出 1 条 1024 维、全部有限、L2 范数为 1 的向量；
- rerank 模型：校验对 1 组文本对输出 1 个有限分数，并检查相关文本得分高于无关文本；
- 输出运行设备（GPU / CPU）、GPU 型号、加载耗时与推理耗时；
- ``--verify-fallback`` / ``--fallback-only``：在 GPU 构建阶段注入显存不足错误，强制 GPU 加载失败，验证已回退 CPU
  且 ``gpu_failure`` 有记录（需求 21.11）。

模型目录只读：脚本不写入模型目录。若目录内没有 ``.manifest.json``（手工放置的模型），
状态检测会得到"未下载"；此时脚本检查运行必需文件齐全后，把状态置为"已下载未加载"再加载。

用法（在 backend 目录下）：
    uv run python scripts/selftest_models.py [--models-dir DIR] [--verify-fallback | --fallback-only]

退出码：全部检查通过为 0，否则为 1。
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import os
import sys
from pathlib import Path

# Windows 控制台默认编码可能不是 UTF-8，统一改为 UTF-8 避免中文输出报错
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001
        pass

# 允许从 backend 目录以外直接运行
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import ENV_MODELS_DIR  # noqa: E402
from app.events import EventBus  # noqa: E402
from app.models.embedding import (  # noqa: E402
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_NAME,
    is_unit_norm,
)
from app.models.loader import (  # noqa: E402
    DeviceInfo,
    LoadedModel,
    ModelSpec,
    RunDevice,
    load_model,
    select_device,
)
from app.models.manifest import LocalModelState  # noqa: E402
from app.models.model_manager import MODEL_ORDER, ModelManager  # noqa: E402
from app.models.reranker import RERANKER_MODEL_NAME  # noqa: E402

# 各模型运行必需的文件（缺失则无法自检）
_REQUIRED_FILES: dict[str, tuple[str, ...]] = {
    EMBEDDING_MODEL_NAME: ("config.json", "modules.json", "tokenizer.json"),
    RERANKER_MODEL_NAME: ("config.json", "tokenizer.json"),
}
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


class Report:
    """收集检查结果并逐行打印。"""

    def __init__(self) -> None:
        self.failures: list[str] = []

    def info(self, text: str) -> None:
        print(text)

    def check(self, ok: bool, text: str) -> bool:
        print(f"[{'通过' if ok else '失败'}] {text}")
        if not ok:
            self.failures.append(text)
        return ok


def _files_present(models_dir: Path, model: str) -> list[str]:
    """返回缺失的必需文件名（空列表表示齐全）。"""
    model_dir = models_dir / model
    missing = [f for f in _REQUIRED_FILES[model] if not (model_dir / f).is_file()]
    if not any((model_dir / w).is_file() for w in _WEIGHT_FILES):
        missing.append("/".join(_WEIGHT_FILES))
    return missing


def _describe(manager: ModelManager, model: str) -> str:
    st = manager.status(model)
    device = st.device.value if st.device else "-"
    load_ms = f"{st.load_ms} ms" if st.load_ms is not None else "-"
    return f"设备={device}（{st.device_name}） 加载耗时={load_ms} 状态={st.state.value}"


async def _prepare(manager: ModelManager, models_dir: Path, report: Report) -> bool:
    """启动检测；无清单的手工放置模型在文件齐全时置为"已下载未加载"。"""
    await manager.detect_all()
    ok = True
    for model in MODEL_ORDER:
        state = manager.state(model)
        if state is LocalModelState.DOWNLOADED:
            continue
        missing = _files_present(models_dir, model)
        if missing:
            report.check(False, f"{model}: 缺少必需文件 {missing}（检测状态：{state.value}）")
            ok = False
            continue
        report.info(f"{model}: 检测状态为「{state.value}」（无 .manifest.json），文件齐全，按已下载处理")
        manager.status(model).state = LocalModelState.DOWNLOADED
    return ok


async def _run_main(models_dir: Path, report: Report) -> None:
    gpu = select_device()
    report.info(f"设备探测: {gpu.device.value}（{gpu.name}，torch 设备 {gpu.torch_device}）")

    manager = ManagerFactory.create(models_dir)
    if not await _prepare(manager, models_dir, report):
        return

    # 逐个自检：self_test 在模型未加载时先加载，再推理一次
    for model in MODEL_ORDER:
        result = await manager.self_test(model, timeout=300.0)
        report.check(
            result.ok,
            f"{model}: 加载 + 推理 {'成功' if result.ok else '失败 ' + str(result.category) + ' ' + str(result.message)}"
            + (f"，推理耗时 {result.elapsed_ms} ms" if result.ok else ""),
        )
        report.info(f"  {_describe(manager, model)}")

    # 嵌入模型：维度、有限性、归一化、语义相近性
    if manager.embedding.ready:
        texts = ["今天天气很好", "今天的天气不错", "Python 是一门编程语言"]
        vectors = await asyncio.to_thread(manager.embedding.encode, texts)
        dims = {len(v) for v in vectors}
        report.check(
            len(vectors) == len(texts) and dims == {EMBEDDING_DIMENSION},
            f"嵌入输出 {len(vectors)} 条，维度={sorted(dims)}（期望 {EMBEDDING_DIMENSION}）",
        )
        report.check(
            all(math.isfinite(x) for v in vectors for x in v), "嵌入向量全部为有限数值"
        )
        report.check(all(is_unit_norm(v) for v in vectors), "嵌入向量 L2 范数为 1")
        sim_close = sum(a * b for a, b in zip(vectors[0], vectors[1], strict=True))
        sim_far = sum(a * b for a, b in zip(vectors[0], vectors[2], strict=True))
        report.check(
            sim_close > sim_far,
            f"语义相近句余弦相似度 {sim_close:.4f} > 无关句 {sim_far:.4f}",
        )

    # rerank 模型：单个有限分数；相关文本得分更高
    if manager.reranker.ready:
        one = await asyncio.to_thread(manager.reranker.score, "什么是向量数据库", ["向量数据库用于存储和检索嵌入向量。"])
        report.check(
            len(one) == 1 and math.isfinite(one[0]) and 0.0 <= one[0] <= 1.0,
            f"rerank 单文本对分数 = {one}（须为 1 个 0–1 的有限数值）",
        )
        scores = await asyncio.to_thread(
            manager.reranker.score,
            "什么是向量数据库",
            ["向量数据库用于存储和检索嵌入向量。", "今天晚上吃什么比较好。"],
        )
        report.check(
            len(scores) == 2 and all(math.isfinite(s) for s in scores) and scores[0] > scores[1],
            f"rerank 相关文本分数 {scores[0]:.4f} > 无关文本 {scores[1]:.4f}",
        )

    for model in MODEL_ORDER:
        st = manager.status(model)
        report.info(
            f"汇总 {model}: 状态={st.state.value} 设备={st.device.value if st.device else '-'}"
            f"（{st.device_name}） 加载耗时={st.load_ms} ms GPU 回退原因={st.gpu_failure}"
        )
    await manager.aclose()


class ManagerFactory:
    """创建使用独立事件总线的 Model_Manager（脚本不依赖应用的全局状态）。"""

    @staticmethod
    def create(models_dir: Path, loader=load_model) -> ModelManager:  # type: ignore[no-untyped-def]
        return ModelManager(models_dir, bus=EventBus(), loader=loader)


async def _run_fallback(models_dir: Path, report: Report) -> None:
    """强制 GPU 加载失败，验证回退 CPU（需求 21.11）。"""
    report.info("--- GPU 失败回退 CPU 验证（GPU 构建阶段注入显存不足错误） ---")
    fake_gpu = DeviceInfo(RunDevice.GPU, "cuda:0", "模拟故障 GPU")

    def loader(spec: ModelSpec, model_dir: Path) -> LoadedModel:
        def build(path: Path, device: DeviceInfo):  # type: ignore[no-untyped-def]
            if device.device is RunDevice.GPU:
                raise RuntimeError("CUDA out of memory.（自检注入的 GPU 故障）")
            return spec.build(path, device)

        failing = ModelSpec(name=spec.name, build=build, warmup=spec.warmup)
        return load_model(failing, model_dir, device_probe=lambda: fake_gpu)

    manager = ManagerFactory.create(models_dir, loader=loader)
    if not await _prepare(manager, models_dir, report):
        return
    for model in MODEL_ORDER:
        result = await manager.self_test(model, timeout=600.0)
        st = manager.status(model)
        report.check(
            result.ok and st.device is RunDevice.CPU and bool(st.gpu_failure),
            f"{model}: 回退 CPU 后自检 {'成功' if result.ok else '失败'}，设备="
            f"{st.device.value if st.device else '-'}，加载耗时={st.load_ms} ms，"
            f"GPU 失败原因={(st.gpu_failure or '')[:120]}",
        )
    await manager.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description="模型加载 / 推理自检")
    parser.add_argument("--models-dir", type=Path, default=None, help="模型目录，默认取应用配置")
    parser.add_argument("--verify-fallback", action="store_true", help="额外验证 GPU 失败回退 CPU")
    parser.add_argument("--fallback-only", action="store_true", help="只验证 GPU 失败回退 CPU")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    models_dir = args.models_dir or Path(
        os.environ.get(ENV_MODELS_DIR) or Path(__file__).resolve().parents[2] / "models"
    )
    print(f"模型目录: {models_dir}")

    report = Report()

    async def run() -> None:
        if not args.fallback_only:
            await _run_main(models_dir, report)
        if args.verify_fallback or args.fallback_only:
            await _run_fallback(models_dir, report)

    asyncio.run(run())

    if report.failures:
        print(f"\n结论: 自检未通过，共 {len(report.failures)} 项失败")
        return 1
    print("\n结论: 自检全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
