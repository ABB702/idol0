"""模型文件清单：来源解析、白名单、`.manifest.json` 读写与状态检测（不依赖网络）。"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from app.models.manifest import (
    MANIFEST_FILENAME,
    DownloadSource,
    LocalModelState,
    ManifestFetchError,
    ManifestFile,
    ModelManifest,
    detect_state,
    fetch_manifest,
    file_url,
    is_runtime_file,
    parse_hf_tree,
    parse_modelscope_files,
    read_manifest,
    scan_local_files,
    write_manifest,
)

SHA_A = "a" * 64
SHA_B = "b" * 64

# 依据 2025-10 对 BAAI/bge-reranker-v2-m3 的实测响应裁剪
MODELSCOPE_PAYLOAD = {
    "Code": 200,
    "Success": True,
    "Message": "success",
    "Data": {
        "Files": [
            {"Type": "tree", "Path": "assets", "Size": 0, "Sha256": ""},
            {"Type": "blob", "Path": ".gitattributes", "Size": 1624, "Sha256": SHA_A},
            {"Type": "blob", "Path": "README.md", "Size": 17229, "Sha256": SHA_A},
            {"Type": "blob", "Path": "assets/miracl-bge-m3.png", "Size": 52028, "Sha256": SHA_A},
            {"Type": "blob", "Path": "config.json", "Size": 795, "Sha256": SHA_A},
            {"Type": "blob", "Path": "configuration.json", "Size": 77, "Sha256": SHA_A},
            {"Type": "blob", "Path": "model.safetensors", "Size": 2271071852, "Sha256": SHA_B},
            {"Type": "blob", "Path": "onnx/model.onnx_data", "Size": 2266820608, "Sha256": SHA_B},
            {"Type": "blob", "Path": "tokenizer.json", "Size": 17098273, "Sha256": ""},
        ]
    },
}

HF_PAYLOAD = [
    {"type": "directory", "path": "assets", "size": 0, "oid": "x"},
    {"type": "file", "path": "README.md", "size": 17229, "oid": "x"},
    {"type": "file", "path": "config.json", "size": 795, "oid": "x"},
    {
        "type": "file",
        "path": "model.safetensors",
        "size": 2271071852,
        "oid": "x",
        "lfs": {"oid": SHA_B, "size": 2271071852, "pointerSize": 134},
    },
    {"type": "file", "path": "onnx/model.onnx", "size": 5, "oid": "x", "lfs": {"oid": SHA_A, "size": 5}},
    {"type": "file", "path": "1_Pooling/config.json", "size": 191, "oid": "x"},
]


def _manifest(*files: ManifestFile) -> ModelManifest:
    return ModelManifest(
        source=DownloadSource.MODELSCOPE,
        repo_id="BAAI/bge-m3",
        files=tuple(files),
        fetched_at="2025-10-25T00:00:00+00:00",
    )


# ------------------------------ 白名单 ------------------------------ #


@pytest.mark.parametrize(
    "path",
    [
        "pytorch_model.bin",
        "model.safetensors",
        "colbert_linear.pt",
        "sparse_linear.pt",
        "config.json",
        "tokenizer.json",
        "sentencepiece.bpe.model",
        "modules.json",
        "1_Pooling/config.json",
        "sentence_bert_config.json",
        "config_sentence_transformers.json",
    ],
)
def test_runtime_files_are_whitelisted(path: str) -> None:
    assert is_runtime_file(path)


@pytest.mark.parametrize(
    "path",
    [
        "onnx/model.onnx_data",
        "onnx/config.json",
        "onnx/tokenizer.json",
        "imgs/long.jpg",
        "long.jpg",
        "assets/BEIR-bge-en-v1.5.png",
        "README.md",
        ".gitattributes",
        "configuration.json",
        "model.safetensors.part",
    ],
)
def test_non_runtime_files_are_excluded(path: str) -> None:
    assert not is_runtime_file(path)


# ------------------------------ 来源解析 ------------------------------ #


def test_parse_modelscope_filters_and_maps_fields() -> None:
    files = parse_modelscope_files(MODELSCOPE_PAYLOAD)
    assert [f.path for f in files] == ["config.json", "model.safetensors", "tokenizer.json"]
    by_path = {f.path: f for f in files}
    assert by_path["model.safetensors"] == ManifestFile("model.safetensors", 2271071852, SHA_B)
    assert by_path["tokenizer.json"].sha256 is None  # 空串视为未提供


def test_parse_modelscope_error_payload() -> None:
    with pytest.raises(ValueError):
        parse_modelscope_files({"Code": 500, "Success": False, "Message": "boom"})


def test_parse_hf_uses_lfs_oid_as_sha256() -> None:
    files = parse_hf_tree(HF_PAYLOAD)
    assert [f.path for f in files] == ["1_Pooling/config.json", "config.json", "model.safetensors"]
    by_path = {f.path: f for f in files}
    assert by_path["model.safetensors"].sha256 == SHA_B
    assert by_path["config.json"].sha256 is None  # 非 LFS 文件只有 git oid，无 SHA-256


# ------------------------------ 清单获取 ------------------------------ #


@pytest.mark.parametrize(
    ("source", "host"),
    [
        (DownloadSource.MODELSCOPE, "modelscope.cn"),
        (DownloadSource.HF_MIRROR, "hf-mirror.com"),
        (DownloadSource.HUGGINGFACE, "huggingface.co"),
    ],
)
async def test_fetch_manifest_from_each_source(source: DownloadSource, host: str) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.url.host == host
        if source is DownloadSource.MODELSCOPE:
            assert request.url.path == "/api/v1/models/BAAI/bge-reranker-v2-m3/repo/files"
            assert request.url.params["Recursive"] == "true"
            return httpx.Response(200, json=MODELSCOPE_PAYLOAD)
        assert request.url.path == "/api/models/BAAI/bge-reranker-v2-m3/tree/main"
        assert request.url.params["recursive"] == "true"
        return httpx.Response(200, json=HF_PAYLOAD)

    now = datetime(2025, 10, 25, 8, 0, 0, tzinfo=UTC)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        manifest = await fetch_manifest(source, "bge-reranker-v2-m3", client=client, now=now)
    assert manifest.source is source
    assert manifest.repo_id == "BAAI/bge-reranker-v2-m3"
    assert manifest.fetched_at == "2025-10-25T08:00:00+00:00"
    assert any(f.path == "model.safetensors" and f.size == 2271071852 for f in manifest.files)
    assert all(is_runtime_file(f.path) for f in manifest.files)
    assert len(seen) == 1


async def test_fetch_manifest_follows_hf_pagination() -> None:
    page2 = [{"type": "file", "path": "modules.json", "size": 349, "oid": "x"}]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("page") == "2":
            return httpx.Response(200, json=page2)
        return httpx.Response(
            200,
            json=HF_PAYLOAD,
            headers={"Link": '<https://huggingface.co/api/models/BAAI/bge-m3/tree/main?page=2>; rel="next"'},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        manifest = await fetch_manifest(DownloadSource.HUGGINGFACE, "bge-m3", client=client)
    assert "modules.json" in {f.path for f in manifest.files}


@pytest.mark.parametrize(
    ("exc", "category"),
    [
        (httpx.ConnectError("no route"), ManifestFetchError.CATEGORY_UNREACHABLE),
        (httpx.ReadTimeout("slow"), ManifestFetchError.CATEGORY_TIMEOUT),
    ],
)
async def test_fetch_manifest_network_errors_are_categorized(exc: Exception, category: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ManifestFetchError) as info:
            await fetch_manifest(DownloadSource.HF_MIRROR, "bge-m3", client=client)
    assert info.value.category == category


async def test_fetch_manifest_http_error_and_bad_body() -> None:
    def bad_status(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    def bad_body(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    for handler in (bad_status, bad_body):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(ManifestFetchError) as info:
                await fetch_manifest(DownloadSource.MODELSCOPE, "bge-m3", client=client)
        assert info.value.category == ManifestFetchError.CATEGORY_SOURCE_ERROR


def test_file_url() -> None:
    assert file_url(DownloadSource.HF_MIRROR, "BAAI/bge-m3", "1_Pooling/config.json") == (
        "https://hf-mirror.com/BAAI/bge-m3/resolve/main/1_Pooling/config.json"
    )
    assert file_url(DownloadSource.MODELSCOPE, "BAAI/bge-m3", "config.json") == (
        "https://modelscope.cn/api/v1/models/BAAI/bge-m3/repo?Revision=master&FilePath=config.json"
    )


# ------------------------------ .manifest.json 读写 ------------------------------ #


def test_manifest_roundtrip(tmp_path: Path) -> None:
    m = _manifest(ManifestFile("config.json", 687, None), ManifestFile("pytorch_model.bin", 10, SHA_A))
    path = write_manifest(tmp_path / "bge-m3", m)
    assert path.name == MANIFEST_FILENAME
    assert read_manifest(tmp_path / "bge-m3") == m


def test_read_manifest_missing_or_corrupt_is_none(tmp_path: Path) -> None:
    assert read_manifest(tmp_path) is None
    (tmp_path / MANIFEST_FILENAME).write_text("{not json", encoding="utf-8")
    assert read_manifest(tmp_path) is None
    (tmp_path / MANIFEST_FILENAME).write_text('{"version": 1}', encoding="utf-8")
    assert read_manifest(tmp_path) is None


def test_scan_local_files_includes_part_and_skips_manifest(tmp_path: Path) -> None:
    (tmp_path / "1_Pooling").mkdir()
    (tmp_path / "1_Pooling" / "config.json").write_bytes(b"x" * 3)
    (tmp_path / "model.bin.part").write_bytes(b"yy")
    write_manifest(tmp_path, _manifest(ManifestFile("config.json", 1)))
    assert scan_local_files(tmp_path) == {"1_Pooling/config.json": 3, "model.bin.part": 2}
    assert scan_local_files(tmp_path / "missing") == {}


# ------------------------------ 状态检测 ------------------------------ #

_M = _manifest(ManifestFile("config.json", 10), ManifestFile("pytorch_model.bin", 100, SHA_A))


def test_detect_state_complete() -> None:
    assert detect_state(_M, {"config.json": 10, "pytorch_model.bin": 100}) is LocalModelState.DOWNLOADED


def test_detect_state_no_manifest_is_not_downloaded() -> None:
    assert detect_state(None, {"config.json": 10, "pytorch_model.bin": 100}) is LocalModelState.NOT_DOWNLOADED


def test_detect_state_no_model_files_is_not_downloaded() -> None:
    assert detect_state(_M, {}) is LocalModelState.NOT_DOWNLOADED
    # 只有 ModelScope 元数据文件，不算模型文件
    assert detect_state(_M, {".msc": 983, ".mv": 36}) is LocalModelState.NOT_DOWNLOADED


@pytest.mark.parametrize(
    "local",
    [
        {"config.json": 10},  # 缺文件
        {"config.json": 10, "pytorch_model.bin": 99},  # 大小不一致
        {"config.json": 10, "pytorch_model.bin": 101},  # 大小不一致（偏大）
        {"pytorch_model.bin.part": 40},  # 只有未完成文件
    ],
)
def test_detect_state_partial_is_paused(local: dict[str, int]) -> None:
    assert detect_state(_M, local) is LocalModelState.PAUSED


def test_detect_state_ignores_extra_files() -> None:
    local = {"config.json": 10, "pytorch_model.bin": 100, "README.md": 5, ".msc": 1}
    assert detect_state(_M, local) is LocalModelState.DOWNLOADED
