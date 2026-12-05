"""torch cu128 自检脚本（风险 R1）。

输出 torch 版本、CUDA 可用性、GPU 计算能力与名称，并在 GPU 上对小张量做 fp16 矩阵乘法。
CUDA 不可用或 GPU 运算失败时只记录结果并提示"将以 CPU 运行"，退出码仍为 0
（需求 21 的 CPU 回退保证功能可用），不会更换 torch 版本。

用法（在 backend 目录下）：uv run python scripts/check_torch.py
"""

from __future__ import annotations

import sys
import time

# Windows 控制台默认编码可能不是 UTF-8，统一改为 UTF-8 避免中文输出报错
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001
        pass

EXPECTED_CAPABILITY = (12, 0)  # RTX 5080（Blackwell）


def main() -> int:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 无法导入 torch: {type(exc).__name__}: {exc}")
        print("结论: torch 不可用，将以 CPU 运行（嵌入与重排由 CPU 路径兜底，请检查 uv sync 结果）")
        return 0

    print(f"torch.__version__ = {torch.__version__}")
    print(f"torch.version.cuda = {torch.version.cuda}")

    cuda_ok = bool(torch.cuda.is_available())
    print(f"torch.cuda.is_available() = {cuda_ok}")

    if not cuda_ok:
        print("结论: CUDA 不可用，将以 CPU 运行（需求 21 的 CPU 回退保证功能可用）")
        return 0

    try:
        capability = tuple(torch.cuda.get_device_capability(0))
        name = torch.cuda.get_device_name(0)
        print(f"torch.cuda.get_device_capability(0) = {capability}")
        print(f"GPU 名称 = {name}")
        if capability != EXPECTED_CAPABILITY:
            print(
                f"[提示] 计算能力 {capability} 与 RTX 5080 预期的 {EXPECTED_CAPABILITY} 不一致，"
                "若不是 RTX 5080 可忽略"
            )
        print(f"torch 编译支持的架构 = {torch.cuda.get_arch_list()}")

        # 在 GPU 上对小张量做 fp16 矩阵乘法
        a = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        b = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        torch.cuda.synchronize()
        start = time.perf_counter()
        c = a @ b
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
        finite = bool(torch.isfinite(c).all().item())
        print(
            f"GPU fp16 矩阵乘法: 形状={tuple(c.shape)} dtype={c.dtype} "
            f"device={c.device} 耗时={elapsed_ms:.2f} ms 结果全部有限={finite}"
        )
        if not finite:
            raise RuntimeError("fp16 矩阵乘法结果包含非有限值")
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] GPU 自检失败: {type(exc).__name__}: {exc}")
        print("结论: GPU 运算不可用，将以 CPU 运行（需求 21 的 CPU 回退保证功能可用）")
        return 0

    print("结论: CUDA 可用，fp16 矩阵乘法通过，将以 GPU 运行")
    return 0


if __name__ == "__main__":
    sys.exit(main())
