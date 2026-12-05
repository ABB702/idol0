"""模型加载、Embedding_Client、Reranker 的单元测试（需求 21.10–21.12、2.13、10.1、20.3）。

全部使用假加载器 / 假模型，不依赖真实模型文件或 GPU。
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.models.embedding import (
    EMBEDDING_DIMENSION,
    EMBEDDING_SPEC,
    EmbeddingClient,
    is_unit_norm,
    l2_normalize,
    warmup_embedding,
)
from app.models.errors import (
    LoadFailureCategory,
    ModelLoadError,
    ModelNotReady,
    WarmupOutputError,
)
from app.models.loader import (
    CPU_DEVICE,
    DeviceInfo,
    LoadedModel,
    ModelSpec,
    RunDevice,
    get_inference_executor,
    load_model,
)
from app.models.reranker import Reranker, sigmoid, warmup_reranker
from app.retrieval.rerank_flow import Reranker as RerankerProtocol  # noqa: F401 - 协议兼容性检查

GPU = DeviceInfo(RunDevice.GPU, "cuda:0", "NVIDIA GeForce RTX 5080")
MODEL_DIR = Path("unused")


def _spec(build, warmup=lambda m: None, name: str = "fake-model") -> ModelSpec:
    return ModelSpec(name=name, build=build, warmup=warmup)


def _load(spec: ModelSpec, device: DeviceInfo = GPU, timeout: float = 5.0) -> LoadedModel:
    return load_model(spec, MODEL_DIR, timeout_seconds=timeout, device_probe=lambda: device)


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


# --------------------------------------------------------------------------- #
# 加载：GPU 成功 / 回退 / CPU 失败
# --------------------------------------------------------------------------- #


def test_gpu_success_uses_first_gpu_without_warning(caplog: pytest.LogCaptureFixture) -> None:
    seen: list[DeviceInfo] = []

    def build(_path: Path, device: DeviceInfo) -> str:
        seen.append(device)
        return "model-on-gpu"

    with caplog.at_level(logging.DEBUG):
        loaded = _load(_spec(build))

    assert seen == [GPU]
    assert loaded.model == "model-on-gpu"
    assert loaded.device is RunDevice.GPU
    assert loaded.device_name == GPU.name
    assert loaded.gpu_failure is None
    assert loaded.load_seconds >= 0
    assert _warnings(caplog) == []


def test_no_gpu_loads_on_cpu_directly(caplog: pytest.LogCaptureFixture) -> None:
    seen: list[str] = []

    def build(_path: Path, device: DeviceInfo) -> str:
        seen.append(device.torch_device)
        return "m"

    with caplog.at_level(logging.DEBUG):
        loaded = _load(_spec(build), device=CPU_DEVICE)

    assert seen == ["cpu"]
    assert loaded.device is RunDevice.CPU
    assert loaded.gpu_failure is None
    assert _warnings(caplog) == []


@pytest.mark.parametrize(
    ("exc", "expected_reason"),
    [
        (RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"), "显存不足"),
        (RuntimeError("CUDA error: no kernel image is available for execution"), "计算能力"),
    ],
)
def test_gpu_build_failure_falls_back_to_cpu_and_warns(
    caplog: pytest.LogCaptureFixture, exc: Exception, expected_reason: str
) -> None:
    devices: list[str] = []

    def build(_path: Path, device: DeviceInfo) -> str:
        devices.append(device.torch_device)
        if device.device is RunDevice.GPU:
            raise exc
        return "cpu-model"

    with caplog.at_level(logging.DEBUG):
        loaded = _load(_spec(build))

    assert devices == ["cuda:0", "cpu"]
    assert loaded.device is RunDevice.CPU
    assert loaded.model == "cpu-model"
    assert loaded.gpu_failure is not None and expected_reason in loaded.gpu_failure
    warns = _warnings(caplog)
    assert len(warns) == 1
    assert GPU.name in warns[0] and expected_reason in warns[0]


def test_gpu_warmup_exception_falls_back_to_cpu(caplog: pytest.LogCaptureFixture) -> None:
    def build(_path: Path, device: DeviceInfo) -> DeviceInfo:
        return device

    def warmup(model: DeviceInfo) -> None:
        if model.device is RunDevice.GPU:
            raise RuntimeError("warmup kernel crashed")

    with caplog.at_level(logging.DEBUG):
        loaded = _load(_spec(build, warmup))

    assert loaded.device is RunDevice.CPU
    assert loaded.gpu_failure is not None and "预热推理报错" in loaded.gpu_failure
    assert GPU.name in _warnings(caplog)[0]


def test_gpu_warmup_wrong_embedding_dimension_falls_back_to_cpu(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FakeSt:
        def __init__(self, dim: int) -> None:
            self.dim = dim

        def encode(self, texts, **_kw):
            return np.ones((len(texts), self.dim), dtype=np.float32)

    def build(_path: Path, device: DeviceInfo) -> FakeSt:
        return FakeSt(512 if device.device is RunDevice.GPU else EMBEDDING_DIMENSION)

    with caplog.at_level(logging.DEBUG):
        loaded = _load(_spec(build, warmup_embedding, name="bge-m3"))

    assert loaded.device is RunDevice.CPU
    assert loaded.gpu_failure is not None and "输出不符合要求" in loaded.gpu_failure
    assert "512" in loaded.gpu_failure
    assert GPU.name in _warnings(caplog)[0]


def test_gpu_timeout_falls_back_and_late_result_is_discarded(
    caplog: pytest.LogCaptureFixture,
) -> None:
    release = threading.Event()

    def build(_path: Path, device: DeviceInfo) -> str:
        if device.device is RunDevice.GPU:
            release.wait(10)
            return "late-gpu-model"
        return "cpu-model"

    with caplog.at_level(logging.DEBUG):
        loaded = _load(_spec(build), timeout=0.2)
        assert loaded.model == "cpu-model"
        assert loaded.device is RunDevice.CPU
        assert loaded.gpu_failure is not None and "超时" in loaded.gpu_failure
        assert GPU.name in _warnings(caplog)[0]

        # 放行后台线程：其结果必须被丢弃（风险 R3）
        release.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if any("已丢弃" in r.getMessage() for r in caplog.records):
                break
            time.sleep(0.02)
        else:
            pytest.fail("超时后完成的加载结果没有被丢弃")


@pytest.mark.parametrize(
    ("exc", "category"),
    [
        (RuntimeError("PytorchStreamReader failed reading zip archive: failed finding central directory"), LoadFailureCategory.CORRUPTED),
        (OSError("Unable to load weights from pytorch checkpoint file"), LoadFailureCategory.CORRUPTED),
        (FileNotFoundError("pytorch_model.bin"), LoadFailureCategory.CORRUPTED),
        (MemoryError(), LoadFailureCategory.OUT_OF_MEMORY),
        (RuntimeError("[enforce fail at alloc_cpu.cpp] DefaultCPUAllocator: not enough memory"), LoadFailureCategory.OUT_OF_MEMORY),
        (ValueError("something unexpected"), LoadFailureCategory.OTHER),
    ],
)
def test_cpu_failure_reports_category(exc: Exception, category: LoadFailureCategory) -> None:
    def build(_path: Path, _device: DeviceInfo) -> str:
        raise exc

    with pytest.raises(ModelLoadError) as info:
        _load(_spec(build), device=CPU_DEVICE)

    assert info.value.category is category
    assert info.value.model_name == "fake-model"
    assert category.value in str(info.value)


def test_cpu_failure_after_gpu_failure_raises_load_error(caplog: pytest.LogCaptureFixture) -> None:
    def build(_path: Path, device: DeviceInfo) -> str:
        raise MemoryError() if device.device is RunDevice.CPU else RuntimeError("CUDA out of memory")

    with caplog.at_level(logging.DEBUG), pytest.raises(ModelLoadError) as info:
        _load(_spec(build))

    assert info.value.category is LoadFailureCategory.OUT_OF_MEMORY
    assert len(_warnings(caplog)) == 1  # GPU 失败的 WARN


def test_cpu_timeout_reports_timeout_category() -> None:
    release = threading.Event()

    def build(_path: Path, _device: DeviceInfo) -> str:
        release.wait(10)
        return "late"

    try:
        with pytest.raises(ModelLoadError) as info:
            _load(_spec(build), device=CPU_DEVICE, timeout=0.2)
    finally:
        release.set()
    assert info.value.category is LoadFailureCategory.TIMEOUT


def test_cpu_wrong_warmup_output_is_other_error() -> None:
    class Bad:
        def predict(self, pairs, **_kw):
            return np.array([float("nan")])

    with pytest.raises(ModelLoadError) as info:
        _load(_spec(lambda *_: Bad(), warmup_reranker), device=CPU_DEVICE)
    assert info.value.category is LoadFailureCategory.OTHER


def test_real_specs_have_expected_names() -> None:
    assert EMBEDDING_SPEC.name == "bge-m3"


# --------------------------------------------------------------------------- #
# Embedding_Client
# --------------------------------------------------------------------------- #


class FakeEncoder:
    """记录每次 encode 调用的批次；向量由文本长度确定，未归一化。"""

    def __init__(self, dim: int = EMBEDDING_DIMENSION) -> None:
        self.dim = dim
        self.batches: list[list[str]] = []
        self.threads: set[str] = set()

    def encode(self, texts, **_kw):
        self.batches.append(list(texts))
        self.threads.add(threading.current_thread().name)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i, 0] = 3.0 * (len(t) + 1)
            out[i, 1] = 4.0 * (len(t) + 1)
        return out


def _embedding_client(model: Any, batch_size: int = 16) -> EmbeddingClient:
    client = EmbeddingClient(batch_size=batch_size)
    client.attach(LoadedModel(model, RunDevice.CPU, "CPU", 0.0))
    return client


def test_embedding_not_ready_raises() -> None:
    client = EmbeddingClient()
    assert not client.ready
    with pytest.raises(ModelNotReady) as info:
        client.encode(["a"])
    assert info.value.model_name == "bge-m3"


def test_embedding_detach_makes_client_not_ready() -> None:
    client = _embedding_client(FakeEncoder())
    assert client.ready and client.device is RunDevice.CPU
    client.detach()
    assert not client.ready
    with pytest.raises(ModelNotReady):
        client.encode(["a"])


def test_embedding_splits_into_batches_of_16_and_keeps_order() -> None:
    model = FakeEncoder()
    client = _embedding_client(model)
    texts = ["x" * i for i in range(40)]

    vectors = client.encode(texts)

    assert [len(b) for b in model.batches] == [16, 16, 8]
    assert [t for b in model.batches for t in b] == texts
    assert len(vectors) == 40 and all(len(v) == EMBEDDING_DIMENSION for v in vectors)
    assert all(isinstance(x, float) for x in vectors[0][:3])


def test_embedding_vectors_are_l2_normalized() -> None:
    client = _embedding_client(FakeEncoder())
    vectors = client.encode(["a", "bb", "ccc"])
    assert all(is_unit_norm(v, 1e-6) for v in vectors)
    assert vectors[0][0] == pytest.approx(0.6, abs=1e-6)
    assert vectors[0][1] == pytest.approx(0.8, abs=1e-6)


def test_embedding_empty_input_returns_empty_without_calling_model() -> None:
    model = FakeEncoder()
    assert _embedding_client(model).encode([]) == []
    assert model.batches == []


def test_l2_normalize_keeps_zero_vector_finite() -> None:
    out = l2_normalize(np.zeros((2, 4), dtype=np.float32))
    assert np.isfinite(out).all() and not out.any()


def test_embedding_runs_on_single_shared_inference_thread() -> None:
    model = FakeEncoder()
    client = _embedding_client(model)
    errors: list[BaseException] = []

    def work() -> None:
        try:
            client.encode(["a", "b"])
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(model.threads) == 1
    assert next(iter(model.threads)).startswith("model-infer")
    assert get_inference_executor() is get_inference_executor()


def test_embedding_inference_failure_logs_error_and_reraises(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Broken:
        def encode(self, *_a, **_kw):
            raise RuntimeError("CUDA error: boom")

    client = EmbeddingClient()
    client.attach(LoadedModel(Broken(), RunDevice.GPU, "RTX", 0.0))
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="boom"):
        client.encode(["secret text"])

    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    msg = errors[0]
    assert "embedding" in msg and "bge-m3" in msg and "GPU(RTX)" in msg
    assert "boom" in msg and "ms" in msg
    assert "secret text" not in msg


def test_embedding_wrong_output_shape_is_an_error() -> None:
    class WrongRows:
        def encode(self, texts, **_kw):
            return np.ones((len(texts) + 1, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="形状异常"):
        _embedding_client(WrongRows()).encode(["a"])


# --------------------------------------------------------------------------- #
# Reranker
# --------------------------------------------------------------------------- #


class FakeCrossEncoder:
    """logit = 文本长度 - 5；记录调用。"""

    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs, **_kw):
        self.calls.append(list(pairs))
        return np.array([len(t) - 5.0 for _q, t in pairs], dtype=np.float32)


def _reranker(model: Any) -> Reranker:
    r = Reranker()
    r.attach(LoadedModel(model, RunDevice.CPU, "CPU", 0.0))
    return r


def test_reranker_not_ready_raises() -> None:
    with pytest.raises(ModelNotReady) as info:
        Reranker().score("q", ["a"])
    assert info.value.model_name == "bge-reranker-v2-m3"


def test_reranker_scores_are_sigmoid_in_unit_interval_and_aligned() -> None:
    model = FakeCrossEncoder()
    scores = _reranker(model).score("问题", ["a", "bbbbbbbbbb", "c" * 2000])

    assert model.calls == [[("问题", "a"), ("问题", "bbbbbbbbbb"), ("问题", "c" * 2000)]]
    assert len(scores) == 3
    assert all(isinstance(s, float) and 0.0 <= s <= 1.0 for s in scores)
    assert scores[0] == pytest.approx(1 / (1 + np.exp(4.0)))
    assert scores[0] < scores[1] < scores[2]
    assert scores[2] == 1.0  # logit 极大时饱和而不溢出


def test_reranker_empty_texts_returns_empty() -> None:
    model = FakeCrossEncoder()
    assert _reranker(model).score("q", []) == []
    assert model.calls == []


def test_reranker_satisfies_rerank_flow_protocol() -> None:
    from app.retrieval.rerank_flow import rerank_children
    from app.retrieval.types import FusedCandidate

    candidates = [
        FusedCandidate(id=i, content="x" * n, fused_score=0.1) for i, n in enumerate((3, 12, 7))
    ]
    ranked = rerank_children("q", candidates, _reranker(FakeCrossEncoder()))
    assert [r.id for r in ranked] == [1, 2, 0]


def test_reranker_inference_failure_logs_error_and_reraises(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Broken:
        def predict(self, *_a, **_kw):
            raise RuntimeError("rerank boom")

    r = Reranker()
    r.attach(LoadedModel(Broken(), RunDevice.GPU, "RTX", 0.0))
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="rerank boom"):
        r.score("q", ["a"])

    msg = next(r.getMessage() for r in caplog.records if r.levelno == logging.ERROR)
    assert "rerank" in msg and "bge-reranker-v2-m3" in msg and "GPU(RTX)" in msg
    assert "rerank boom" in msg and "ms" in msg


def test_reranker_wrong_score_count_is_an_error() -> None:
    class Short:
        def predict(self, pairs, **_kw):
            return np.array([0.0])

    with pytest.raises(ValueError, match="不一致"):
        _reranker(Short()).score("q", ["a", "b"])


def test_warmup_reranker_rejects_non_finite_and_wrong_count() -> None:
    class Nan:
        def predict(self, pairs, **_kw):
            return np.array([float("inf")])

    class Two:
        def predict(self, pairs, **_kw):
            return np.array([0.1, 0.2])

    with pytest.raises(WarmupOutputError):
        warmup_reranker(Nan())
    with pytest.raises(WarmupOutputError):
        warmup_reranker(Two())
    warmup_reranker(FakeCrossEncoder())  # 正常输出不抛


def test_sigmoid_extremes_are_finite() -> None:
    out = sigmoid(np.array([-1e9, 0.0, 1e9], dtype=np.float32))
    assert np.isfinite(out).all()
    assert out[0] == pytest.approx(0.0, abs=1e-200) and out[1] == 0.5 and out[2] == 1.0
