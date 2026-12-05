"""Model_Manager 单元测试：状态机、队列与去重、暂停 / 续传、校验、磁盘空间、加载与自检。

依赖（清单获取、下载、校验、加载）全部以内存假实现注入，不访问网络、不加载真实模型。
"""

from __future__ import annotations

import asyncio
from collections import namedtuple
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.events import EventBus
from app.models.downloader import DownloadError, DownloadProgress
from app.models.errors import LoadFailureCategory, ModelLoadError
from app.models.loader import LoadedModel, ModelSpec, RunDevice
from app.models.manifest import (
    DownloadSource,
    LocalModelState,
    ManifestFetchError,
    ManifestFile,
    ModelManifest,
    read_manifest,
    write_manifest,
)
from app.models.model_manager import (
    MODEL_ORDER,
    ModelManager,
    SelfTestFailure,
    UnknownModelError,
)
from app.models.verifier import VerifyResult

M3, RR = MODEL_ORDER
FILES = {"weights.bin": 40, "config.json": 10}
S = LocalModelState


def make_manifest(source: DownloadSource, model: str) -> ModelManifest:
    return ModelManifest(
        source=source,
        repo_id=f"BAAI/{model}",
        files=tuple(ManifestFile(p, n) for p, n in FILES.items()),
        fetched_at="2025-01-01T00:00:00+00:00",
    )


def write_files(model_dir: Path, *, only: tuple[str, ...] | None = None) -> None:
    for path, size in FILES.items():
        if only is None or path in only:
            (model_dir / path).parent.mkdir(parents=True, exist_ok=True)
            (model_dir / path).write_bytes(b"x" * size)


class FakeEmbModel:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def encode(self, batch, **_: Any):
        return np.ones((len(batch), self.dim), dtype=np.float32)


class FakeRerankModel:
    def predict(self, pairs, **_: Any):
        return np.zeros(len(pairs), dtype=np.float32)


class Env:
    """一组可编排的假依赖。"""

    def __init__(self, tmp_path: Path) -> None:
        self.models_dir = tmp_path / "models"
        self.models_dir.mkdir()
        self.bus = EventBus()
        self.fetch_calls: list[tuple[DownloadSource, str]] = []
        self.fetch_error: Exception | None = None
        self.download_calls: list[tuple[str, bool]] = []
        self.download_errors: dict[str, list[Exception]] = {}
        self.download_gate: dict[str, asyncio.Event] = {}  # 模型名 → 放行前下载阻塞
        self.verify_failures: dict[str, tuple[str, ...]] = {}
        self.load_errors: dict[str, ModelLoadError] = {}
        self.load_gate: dict[str, asyncio.Event] = {}
        self.load_calls: list[str] = []
        self.emb_dim = 1024
        self.manager = ModelManager(
            self.models_dir,
            bus=self.bus,
            manifest_fetcher=self.fetch,
            downloader=self.download,
            verifier=self.verify,
            loader=self.load,
        )

    async def fetch(self, source: DownloadSource, model: str) -> ModelManifest:
        self.fetch_calls.append((source, model))
        if self.fetch_error is not None:
            raise self.fetch_error
        return make_manifest(source, model)

    async def download(self, model_dir: Path, manifest, *, progress=None, discard_partial=False, **_):
        model = model_dir.name
        self.download_calls.append((model, discard_partial))
        if progress is not None:
            progress(DownloadProgress(0, manifest.total_size, 0.0, 0.0, "weights.bin"))
        gate = self.download_gate.get(model)
        if gate is not None:
            await gate.wait()
        errors = self.download_errors.get(model)
        if errors:
            raise errors.pop(0)
        write_files(model_dir)
        if progress is not None:
            progress(DownloadProgress(manifest.total_size, manifest.total_size, 100.0, 1.0, None))

    async def verify(self, model_dir: Path, manifest, *, progress=None, **_) -> VerifyResult:
        bad = self.verify_failures.pop(model_dir.name, ())
        names = tuple(f.path for f in manifest.files)
        return VerifyResult(
            passed=tuple(n for n in names if n not in bad), corrupted=tuple(bad), missing=()
        )

    def load(self, spec: ModelSpec, model_dir: Path) -> LoadedModel:
        self.load_calls.append(spec.name)
        gate = self.load_gate.get(spec.name)
        if gate is not None:
            import time

            deadline = time.monotonic() + 5
            while not gate.is_set() and time.monotonic() < deadline:
                time.sleep(0.005)
        if spec.name in self.load_errors:
            raise self.load_errors[spec.name]
        model = FakeEmbModel(self.emb_dim) if spec.name == M3 else FakeRerankModel()
        return LoadedModel(model, RunDevice.GPU, "Fake GPU", 0.25)

    def prepare_complete(self, model: str, source: DownloadSource = DownloadSource.MODELSCOPE):
        d = self.models_dir / model
        write_files(d)
        write_manifest(d, make_manifest(source, model))

    def events(self, kind: str) -> list[dict[str, Any]]:
        return self._collected.get(kind, [])

    async def collect(self) -> None:
        """开始收集全局总线事件。"""
        self._collected: dict[str, list[dict[str, Any]]] = {}
        sub = self.bus.subscribe()

        async def pump() -> None:
            async for ev in sub:
                self._collected.setdefault(ev.type, []).append(ev.data)

        self._pump = asyncio.create_task(pump())

    async def stop(self) -> None:
        await self.manager.aclose()
        if hasattr(self, "_pump"):
            self._pump.cancel()


@pytest.fixture
async def env(tmp_path: Path):
    e = Env(tmp_path)
    await e.collect()
    yield e
    await e.stop()


async def wait_until(pred: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not pred():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("等待条件超时")
        await asyncio.sleep(0.01)


def states(env: Env) -> tuple[LocalModelState, LocalModelState]:
    return env.manager.state(M3), env.manager.state(RR)


# --------------------------------------------------------------------------- #
# 启动检测与自动加载
# --------------------------------------------------------------------------- #


async def test_detect_states_follow_manifest_rules(env: Env):
    env.prepare_complete(M3)  # 清单 + 文件齐全 → 已下载未加载
    d = env.models_dir / RR
    write_files(d, only=("config.json",))  # 有文件但无清单 → 未下载
    await env.manager.detect_all()
    assert states(env) == (S.DOWNLOADED, S.NOT_DOWNLOADED)

    write_manifest(d, make_manifest(DownloadSource.MODELSCOPE, RR))  # 清单在、文件不全 → 已暂停
    await env.manager.detect_all()
    assert env.manager.state(RR) is S.PAUSED


async def test_start_auto_loads_downloaded_models_and_attaches_clients(env: Env):
    env.prepare_complete(M3)
    env.prepare_complete(RR)
    await env.manager.start()
    await wait_until(lambda: states(env) == (S.READY, S.READY))
    assert env.manager.embedding.ready and env.manager.reranker.ready
    d = env.manager.status_dict(M3)
    assert d["device"] == "GPU" and d["device_name"] == "Fake GPU" and d["load_ms"] == 250
    # 状态变化都发布了 model_state（已下载未加载 → 加载中 → 已就绪）
    seq = [e["state"] for e in env.events("model_state") if e["model"] == M3]
    assert seq == ["已下载未加载", "加载中", "已就绪"]


async def test_state_listener_gets_embedding_ready_signal(env: Env):
    seen: list[tuple[str, LocalModelState, LocalModelState]] = []
    env.manager.add_state_listener(lambda m, old, new: seen.append((m, old, new)))
    env.prepare_complete(M3)
    await env.manager.start()
    await wait_until(lambda: env.manager.state(M3) is S.READY)
    assert (M3, S.LOADING, S.READY) in seen


# --------------------------------------------------------------------------- #
# 下载队列、去重、暂停
# --------------------------------------------------------------------------- #


async def test_download_runs_models_in_order_then_loads(env: Env):
    gate = env.download_gate[M3] = asyncio.Event()
    result = env.manager.download(DownloadSource.HF_MIRROR)
    assert result.accepted == (M3, RR)
    await wait_until(lambda: env.manager.state(M3) is S.DOWNLOADING)
    # 第二个模型排队中：状态保持原状，queued=True
    assert env.manager.state(RR) is S.NOT_DOWNLOADED
    assert env.manager.status_dict(RR)["queued"] is True
    gate.set()
    await wait_until(lambda: states(env) == (S.READY, S.READY))
    assert [m for m, _ in env.download_calls] == [M3, RR]
    assert env.fetch_calls == [(DownloadSource.HF_MIRROR, M3), (DownloadSource.HF_MIRROR, RR)]
    manifest = read_manifest(env.models_dir / M3)
    assert manifest is not None and manifest.source is DownloadSource.HF_MIRROR
    assert env.events("model_progress"), "应发布 model_progress"
    assert env.manager.status_dict(RR)["queued"] is False


async def test_duplicate_download_and_load_requests_are_ignored(env: Env):
    gate = env.download_gate[M3] = asyncio.Event()
    env.manager.download()
    await wait_until(lambda: env.manager.state(M3) is S.DOWNLOADING)
    again = env.manager.download()  # M3 下载中、RR 排队中
    assert again.accepted == () and set(again.ignored) == {M3, RR}
    assert env.manager.resume(M3).accepted == ()
    assert env.manager.retry_load(M3) is False
    gate.set()
    await wait_until(lambda: states(env) == (S.READY, S.READY))
    assert len(env.fetch_calls) == 2 and len(env.download_calls) == 2


async def test_duplicate_retry_load_while_loading_is_ignored(env: Env):
    env.prepare_complete(M3)
    gate = env.load_gate[M3] = asyncio.Event()
    await env.manager.start()
    assert env.manager.state(M3) is S.LOADING
    assert env.manager.retry_load(M3) is False
    gate.set()
    await wait_until(lambda: env.manager.state(M3) is S.READY)
    assert env.load_calls.count(M3) == 1


async def test_pause_downloading_sets_paused_and_continue_resumes(env: Env):
    env.download_gate[M3] = asyncio.Event()
    env.manager.download()
    await wait_until(lambda: env.manager.state(M3) is S.DOWNLOADING)
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    assert await env.manager.pause(M3) is True
    assert loop.time() - t0 < 3
    assert env.manager.state(M3) is S.PAUSED
    # 暂停 M3 后队列里的 RR 会继续下载（单下载协程顺序处理）
    await wait_until(lambda: env.manager.state(RR) is S.READY)

    del env.download_gate[M3]
    assert env.manager.resume(M3).accepted == (M3,)
    await wait_until(lambda: env.manager.state(M3) is S.READY)


async def test_pause_queued_model_only_leaves_queue(env: Env):
    env.download_gate[M3] = asyncio.Event()
    env.manager.download()
    await wait_until(lambda: env.manager.state(M3) is S.DOWNLOADING)
    assert await env.manager.pause(RR) is True
    assert env.manager.state(RR) is S.NOT_DOWNLOADED
    assert env.manager.status_dict(RR)["queued"] is False
    assert await env.manager.pause(RR) is False  # 不再排队，也没有任务


async def test_download_failure_pauses_with_category_and_keeps_going_on_retry(env: Env):
    env.download_errors[M3] = [DownloadError(DownloadError.CATEGORY_TIMEOUT, "weights.bin：超时")]
    env.manager.download(models=[M3])
    await wait_until(lambda: env.manager.state(M3) is S.PAUSED)
    failure = env.manager.status_dict(M3)["failure"]
    assert failure is not None and failure["category"] == "请求超时"

    assert env.manager.resume(M3, DownloadSource.MODELSCOPE).accepted == (M3,)
    await wait_until(lambda: env.manager.state(M3) is S.READY)
    assert env.manager.status_dict(M3)["failure"] is None
    # 同一来源继续时复用清单，不重新获取
    assert len(env.fetch_calls) == 1


async def test_manifest_fetch_failure_pauses_with_category(env: Env):
    env.fetch_error = ManifestFetchError(ManifestFetchError.CATEGORY_UNREACHABLE, "连接被拒绝")
    env.manager.download(models=[M3])
    await wait_until(lambda: env.manager.state(M3) is S.PAUSED)
    assert env.manager.status_dict(M3)["failure"]["category"] == "下载源不可达"


async def test_switching_source_discards_partial_and_uses_new_manifest(env: Env):
    d = env.models_dir / M3
    write_files(d, only=("config.json",))
    write_manifest(d, make_manifest(DownloadSource.MODELSCOPE, M3))
    await env.manager.detect_all()
    assert env.manager.state(M3) is S.PAUSED

    env.manager.resume(M3, DownloadSource.HUGGINGFACE)
    await wait_until(lambda: env.manager.state(M3) is S.READY)
    assert env.download_calls == [(M3, True)]
    manifest = read_manifest(d)
    assert manifest is not None and manifest.source is DownloadSource.HUGGINGFACE


# --------------------------------------------------------------------------- #
# 校验失败 / 磁盘空间
# --------------------------------------------------------------------------- #


async def test_verification_failure_marks_corrupted_and_redownload_recovers(env: Env):
    env.verify_failures[M3] = ("weights.bin",)
    env.manager.download(models=[M3])
    await wait_until(lambda: env.manager.state(M3) is S.CORRUPTED)
    assert env.manager.status_dict(M3)["corrupted_files"] == ["weights.bin"]
    assert env.manager.embedding.ready is False

    assert env.manager.redownload(M3).accepted == (M3,)
    await wait_until(lambda: env.manager.state(M3) is S.READY)
    assert env.manager.status_dict(M3)["corrupted_files"] == []


async def test_redownload_and_resume_only_apply_to_matching_states(env: Env):
    assert env.manager.redownload(M3).accepted == ()  # 未下载不能"重新下载"
    assert env.manager.resume(M3).accepted == ()  # 未下载不能"继续"


async def test_insufficient_disk_keeps_states_and_reports_mb(tmp_path: Path):
    Usage = namedtuple("Usage", "total used free")
    e = Env(tmp_path)
    e.manager._disk_usage = lambda _p: Usage(10**9, 10**9, 30)  # 剩余 30 字节 < 两个模型共 100 字节
    await e.collect()
    try:
        e.manager.download()
        await wait_until(lambda: e.manager.status_dict(M3)["disk_shortage"] is not None)
        assert states(e) == (S.NOT_DOWNLOADED, S.NOT_DOWNLOADED)
        shortage = e.manager.status_dict(M3)["disk_shortage"]
        assert shortage["required_mb"] == round(50 / 1024 / 1024, 1)
        assert shortage["available_mb"] == round(30 / 1024 / 1024, 1)
        # 同批排队的其他模型一并取消，不再有下载 / 清单文件写入
        assert e.manager.status_dict(RR)["queued"] is False
        assert e.download_calls == []
        assert not (e.models_dir / M3 / ".manifest.json").exists()
        # 恢复空间后可再次发起
        e.manager._disk_usage = lambda _p: Usage(10**9, 0, 10**9)
        assert e.manager.download().accepted == (M3, RR)
        await wait_until(lambda: states(e) == (S.READY, S.READY))
        assert e.manager.status_dict(M3)["disk_shortage"] is None
    finally:
        await e.stop()


# --------------------------------------------------------------------------- #
# 加载失败与重试
# --------------------------------------------------------------------------- #


async def test_load_failure_reports_category_and_retry_recovers(env: Env):
    env.prepare_complete(RR)
    env.load_errors[RR] = ModelLoadError(RR, LoadFailureCategory.OUT_OF_MEMORY, "页面文件太小")
    await env.manager.start()
    await wait_until(lambda: env.manager.state(RR) is S.LOAD_FAILED)
    assert env.manager.status_dict(RR)["failure"]["category"] == "内存不足"
    assert env.manager.reranker.ready is False

    del env.load_errors[RR]
    assert env.manager.retry_load(RR) is True
    await wait_until(lambda: env.manager.state(RR) is S.READY)
    assert env.manager.reranker.ready is True


# --------------------------------------------------------------------------- #
# 测试加载 / 推理
# --------------------------------------------------------------------------- #


async def test_self_test_loads_if_needed_then_infers(env: Env):
    env.prepare_complete(M3)
    env.prepare_complete(RR)
    await env.manager.detect_all()
    assert states(env) == (S.DOWNLOADED, S.DOWNLOADED)

    emb = await env.manager.self_test(M3)
    assert emb.ok and emb.device == "GPU" and emb.elapsed_ms is not None and emb.elapsed_ms >= 0
    assert env.manager.state(M3) is S.READY
    rer = await env.manager.self_test(RR)
    assert rer.ok and rer.device == "GPU"


async def test_self_test_failure_categories(env: Env):
    # 未下载 → 模型文件不存在
    res = await env.manager.self_test(M3)
    assert not res.ok and res.category == SelfTestFailure.FILE_MISSING.value

    # 加载失败 → 对应类别
    env.prepare_complete(RR)
    await env.manager.detect_all()
    env.load_errors[RR] = ModelLoadError(RR, LoadFailureCategory.CORRUPTED, "bad")
    res = await env.manager.self_test(RR)
    assert not res.ok and res.category == "模型文件损坏"

    # 嵌入维度不符 → 其他错误
    env.prepare_complete(M3)
    await env.manager.detect_all()
    env.emb_dim = 768
    res = await env.manager.self_test(M3)
    assert not res.ok and res.category == "其他错误"


async def test_self_test_times_out_but_load_continues(env: Env):
    env.prepare_complete(M3)
    gate = env.load_gate[M3] = asyncio.Event()
    await env.manager.detect_all()
    res = await env.manager.self_test(M3, timeout=0.1)
    assert not res.ok and res.category == "推理超时"
    assert env.manager.state(M3) is S.LOADING  # 加载任务没有被超时取消
    gate.set()
    await wait_until(lambda: env.manager.state(M3) is S.READY)


async def test_unknown_model_key_is_rejected(env: Env):
    with pytest.raises(UnknownModelError):
        env.manager.status_dict("nope")
    with pytest.raises(UnknownModelError):
        env.manager.download(models=["nope"])
    with pytest.raises(UnknownModelError):
        await env.manager.self_test("nope")
