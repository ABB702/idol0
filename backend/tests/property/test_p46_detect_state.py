"""属性测试：本地模型状态检测（Property 46）。

**Validates: Requirements 21.1**
"""

from __future__ import annotations

import copy
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from app.models.manifest import (
    DownloadSource,
    LocalModelState,
    ManifestFile,
    ModelManifest,
    detect_state,
    scan_local_files,
)

ALLOWED_STATES = {
    LocalModelState.DOWNLOADED,
    LocalModelState.NOT_DOWNLOADED,
    LocalModelState.PAUSED,
}

# 手写的"运行所需文件"名单（预言函数使用，独立于被测代码里的正则白名单）
RUNTIME_NAMES = [
    "pytorch_model.bin",
    "model.safetensors",
    "model-00001-of-00002.safetensors",
    "colbert_linear.pt",
    "sparse_linear.pt",
    "config.json",
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "1_Pooling/config.json",
]
# 与模型运行无关的文件（README、ModelScope 元数据、图片、onnx 等）
NON_MODEL_NAMES = [
    "README.md",
    ".msc",
    ".mv",
    ".gitattributes",
    "configuration.json",
    "assets/BEIR.png",
    "imgs/long.jpg",
    "onnx/model.onnx_data",
    "notes.txt",
]
UNIVERSE = RUNTIME_NAMES + NON_MODEL_NAMES
# 仅元数据 / 无关文件（含它们的 .part 形式也不算模型文件）
UNRELATED = NON_MODEL_NAMES

sizes = st.integers(min_value=0, max_value=4)  # 小范围，提高"大小恰好一致"的碰撞概率


@st.composite
def manifests(draw, min_files: int = 1) -> ModelManifest:
    paths = draw(st.lists(st.sampled_from(UNIVERSE), min_size=min_files, max_size=8, unique=True))
    files = tuple(ManifestFile(p, draw(sizes)) for p in paths)
    return ModelManifest(DownloadSource.MODELSCOPE, "BAAI/bge-m3", files, "2025-01-01T00:00:00+00:00")


@st.composite
def local_maps(draw) -> dict[str, int]:
    """任意本地文件映射：完整文件与 .part 文件混合。"""
    names = draw(
        st.lists(
            st.sampled_from(UNIVERSE).flatmap(lambda p: st.sampled_from([p, p + ".part"])),
            max_size=12,
            unique=True,
        )
    )
    return {n: draw(sizes) for n in names}


@st.composite
def manifest_and_local(draw) -> tuple[ModelManifest, dict[str, int]]:
    """围绕清单构造本地状态：每个清单文件随机地完整/缺失/大小不符/只有 .part，再混入无关文件。"""
    m = draw(manifests())
    local: dict[str, int] = {}
    for f in m.files:
        kind = draw(st.sampled_from(["ok", "ok", "missing", "wrong_size", "part_only"]))
        if kind == "ok":
            local[f.path] = f.size
        elif kind == "wrong_size":
            local[f.path] = f.size + draw(st.integers(min_value=1, max_value=3))
        elif kind == "part_only":
            local[f.path + ".part"] = draw(sizes)
    extras = draw(local_maps())
    for k, v in extras.items():
        local.setdefault(k, v)
    return m, local


def oracle(manifest: ModelManifest | None, local: dict[str, int]) -> LocalModelState:
    """独立编写的预言函数，直接按设计文档 Property 46 的文字实现。"""
    if manifest is None or len(manifest.files) == 0:
        return LocalModelState.NOT_DOWNLOADED
    wanted = {f.path: f.size for f in manifest.files}
    known = set(wanted) | set(RUNTIME_NAMES)
    has_any_model_file = False
    for name in local:
        stem = name[:-5] if name.endswith(".part") else name
        if stem in known:
            has_any_model_file = True
    if not has_any_model_file:
        return LocalModelState.NOT_DOWNLOADED
    complete = all(p in local and local[p] == s for p, s in wanted.items())
    return LocalModelState.DOWNLOADED if complete else LocalModelState.PAUSED


# Feature: knowledge-agent-app, Property 46: 本地模型状态检测
@given(manifest_and_local())
def test_p46_returns_one_of_three_and_matches_oracle(case):
    manifest, local = case
    state = detect_state(manifest, local)
    assert state in ALLOWED_STATES
    assert state == oracle(manifest, local)


# Feature: knowledge-agent-app, Property 46: 本地模型状态检测
@given(st.one_of(st.none(), manifests(min_files=0)), local_maps())
def test_p46_arbitrary_manifest_and_local_match_oracle(manifest, local):
    state = detect_state(manifest, local)
    assert state in ALLOWED_STATES
    assert state == oracle(manifest, local)


# Feature: knowledge-agent-app, Property 46: 本地模型状态检测
@given(manifests(), local_maps())
def test_p46_all_files_present_is_downloaded_despite_extras(manifest, extras):
    local = dict(extras)
    for f in manifest.files:
        local.pop(f.path + ".part", None)
    for f in manifest.files:
        local[f.path] = f.size  # 完整文件覆盖同名条目；多出的无关文件、README、.msc 保留
    local.setdefault("README.md", 7)
    local.setdefault(".msc", 1)
    assert detect_state(manifest, local) == LocalModelState.DOWNLOADED


# Feature: knowledge-agent-app, Property 46: 本地模型状态检测
@given(st.one_of(st.none(), manifests(min_files=0)), local_maps())
def test_p46_no_manifest_is_not_downloaded(manifest, local):
    if manifest is not None and manifest.files:
        manifest = None
    assert detect_state(manifest, local) == LocalModelState.NOT_DOWNLOADED


# Feature: knowledge-agent-app, Property 46: 本地模型状态检测
@given(
    manifests(),
    st.dictionaries(
        st.sampled_from(UNRELATED).flatmap(lambda p: st.sampled_from([p, p + ".part"])),
        sizes,
        max_size=6,
    ),
)
def test_p46_only_unrelated_files_is_not_downloaded(manifest, local):
    """目录里没有任何模型文件（只有 .msc/.mv/README 等）→ 未下载；清单里恰好列出的文件除外。"""
    listed = {f.path for f in manifest.files}
    local = {k: v for k, v in local.items() if (k[:-5] if k.endswith(".part") else k) not in listed}
    assert detect_state(manifest, local) == LocalModelState.NOT_DOWNLOADED


# Feature: knowledge-agent-app, Property 46: 本地模型状态检测
@given(manifests(), st.data())
def test_p46_partial_states_are_paused(manifest, data):
    """有模型文件但不完整（缺文件 / 大小不一致 / 只有 .part）→ 下载已暂停。"""
    victim = data.draw(st.sampled_from(manifest.files))
    mode = data.draw(st.sampled_from(["missing", "wrong_size", "part_only"]))
    local = {f.path: f.size for f in manifest.files if f is not victim}
    if mode == "wrong_size":
        local[victim.path] = victim.size + data.draw(st.integers(min_value=1, max_value=3))
    elif mode == "part_only":
        local[victim.path + ".part"] = data.draw(sizes)
    # 保证目录里至少有一个模型文件（.part 也算）
    if mode == "missing" and not local:
        local[victim.path + ".part"] = 0
    assert detect_state(manifest, local) == LocalModelState.PAUSED


# Feature: knowledge-agent-app, Property 46: 本地模型状态检测
@given(manifest_and_local())
def test_p46_is_pure_and_deterministic(case):
    manifest, local = case
    manifest_before = copy.deepcopy(manifest)
    local_before = dict(local)
    first = detect_state(manifest, local)
    second = detect_state(manifest, local)
    assert first == second
    assert manifest == manifest_before
    assert local == local_before
    assert list(local) == list(local_before)


# Feature: knowledge-agent-app, Property 46: 本地模型状态检测
def test_p46_scan_local_files_with_detect_state(tmp_path: Path):
    model_dir = tmp_path / "bge-m3"
    manifest = ModelManifest(
        DownloadSource.MODELSCOPE,
        "BAAI/bge-m3",
        (
            ManifestFile("config.json", 5),
            ManifestFile("1_Pooling/config.json", 3),
            ManifestFile("pytorch_model.bin", 10),
        ),
        "2025-01-01T00:00:00+00:00",
    )
    # 目录不存在 → 未下载
    assert detect_state(manifest, scan_local_files(model_dir)) == LocalModelState.NOT_DOWNLOADED

    # 只有元数据 → 未下载
    model_dir.mkdir()
    (model_dir / ".msc").write_bytes(b"x")
    (model_dir / ".mv").write_bytes(b"y")
    assert detect_state(manifest, scan_local_files(model_dir)) == LocalModelState.NOT_DOWNLOADED

    # 只有 .part → 下载已暂停
    (model_dir / "pytorch_model.bin.part").write_bytes(b"1234")
    assert detect_state(manifest, scan_local_files(model_dir)) == LocalModelState.PAUSED

    # 文件齐全但一个大小不符 → 下载已暂停
    (model_dir / "1_Pooling").mkdir()
    (model_dir / "config.json").write_bytes(b"a" * 5)
    (model_dir / "1_Pooling" / "config.json").write_bytes(b"b" * 3)
    (model_dir / "pytorch_model.bin").write_bytes(b"c" * 9)
    assert detect_state(manifest, scan_local_files(model_dir)) == LocalModelState.PAUSED

    # 全部一致（.part 残留、README 不影响）→ 已下载未加载
    (model_dir / "pytorch_model.bin").write_bytes(b"c" * 10)
    (model_dir / "README.md").write_bytes(b"hi")
    assert detect_state(manifest, scan_local_files(model_dir)) == LocalModelState.DOWNLOADED
