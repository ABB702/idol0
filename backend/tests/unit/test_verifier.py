"""app.models.verifier 单元测试（需求 21.8、21.9）。"""

from __future__ import annotations

import asyncio
import hashlib
import threading
from pathlib import Path

import pytest

from app.models.manifest import (
    MANIFEST_FILENAME,
    DownloadSource,
    ManifestFile,
    ModelManifest,
)
from app.models.verifier import (
    UnsafeManifestPathError,
    VerificationCancelled,
    VerifyResult,
    verify_model_files,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _entry(path: str, data: bytes, *, with_hash: bool = True) -> ManifestFile:
    return ManifestFile(path, len(data), _sha(data) if with_hash else None)


def _manifest(*files: ManifestFile) -> ModelManifest:
    return ModelManifest(
        source=DownloadSource.MODELSCOPE,
        repo_id="BAAI/test",
        files=tuple(files),
        fetched_at="2025-01-01T00:00:00+00:00",
    )


def _write(root: Path, rel: str, data: bytes) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


async def test_all_files_match(tmp_path: Path) -> None:
    a, b = b"alpha" * 100, b"beta" * 50
    _write(tmp_path, "a.bin", a)
    _write(tmp_path, "b.json", b)
    result = await verify_model_files(
        tmp_path, _manifest(_entry("a.bin", a), _entry("b.json", b))
    )
    assert result.ok
    assert result.passed == ("a.bin", "b.json")
    assert result.corrupted == () and result.missing == () and result.failed_files == ()
    assert (tmp_path / "a.bin").exists() and (tmp_path / "b.json").exists()


async def test_size_mismatch_is_deleted(tmp_path: Path) -> None:
    good = b"good-content"
    _write(tmp_path, "good.bin", good)
    _write(tmp_path, "bad.bin", b"short")
    manifest = _manifest(_entry("good.bin", good), _entry("bad.bin", b"much longer content"))
    result = await verify_model_files(tmp_path, manifest)
    assert not result.ok
    assert result.corrupted == ("bad.bin",)
    assert result.passed == ("good.bin",)
    assert not (tmp_path / "bad.bin").exists()
    assert (tmp_path / "good.bin").exists()


async def test_hash_mismatch_with_same_size_is_deleted(tmp_path: Path) -> None:
    original = b"x" * 1000
    flipped = bytearray(original)
    flipped[500] ^= 0x01  # 翻转一个字节，大小不变
    _write(tmp_path, "w.bin", bytes(flipped))
    result = await verify_model_files(tmp_path, _manifest(_entry("w.bin", original)))
    assert not result.ok
    assert result.corrupted == ("w.bin",)
    assert not (tmp_path / "w.bin").exists()


async def test_no_hash_only_compares_size(tmp_path: Path) -> None:
    original = b"a" * 64
    _write(tmp_path, "cfg.json", b"b" * 64)  # 大小一致但内容不同
    result = await verify_model_files(
        tmp_path, _manifest(_entry("cfg.json", original, with_hash=False))
    )
    assert result.ok and result.passed == ("cfg.json",)
    assert (tmp_path / "cfg.json").exists()


async def test_no_hash_size_mismatch_is_deleted(tmp_path: Path) -> None:
    _write(tmp_path, "cfg.json", b"123")
    result = await verify_model_files(
        tmp_path, _manifest(ManifestFile("cfg.json", 10, None))
    )
    assert result.corrupted == ("cfg.json",)
    assert not (tmp_path / "cfg.json").exists()


async def test_missing_file_is_reported_not_corrupted(tmp_path: Path) -> None:
    present = b"present"
    _write(tmp_path, "present.bin", present)
    manifest = _manifest(_entry("present.bin", present), _entry("gone.bin", b"gone"))
    result = await verify_model_files(tmp_path, manifest)
    assert not result.ok
    assert result.missing == ("gone.bin",)
    assert result.corrupted == ()
    assert result.failed_files == ("gone.bin",)
    assert result.passed == ("present.bin",)
    assert (tmp_path / "present.bin").exists()


async def test_missing_model_dir_all_missing(tmp_path: Path) -> None:
    result = await verify_model_files(
        tmp_path / "nope", _manifest(_entry("a.bin", b"a"))
    )
    assert result.missing == ("a.bin",) and not result.ok


async def test_subdirectory_files(tmp_path: Path) -> None:
    good, bad = b"pooling-config", b"expected-bytes"
    _write(tmp_path, "1_Pooling/config.json", good)
    _write(tmp_path, "sub/dir/bad.bin", b"wrong-bytes!!")
    manifest = _manifest(
        _entry("1_Pooling/config.json", good), _entry("sub/dir/bad.bin", bad)
    )
    result = await verify_model_files(tmp_path, manifest)
    assert result.passed == ("1_Pooling/config.json",)
    assert result.corrupted == ("sub/dir/bad.bin",)
    assert (tmp_path / "1_Pooling" / "config.json").exists()
    assert not (tmp_path / "sub" / "dir" / "bad.bin").exists()


async def test_multi_chunk_file_and_progress(tmp_path: Path) -> None:
    data = bytes(range(256)) * 40  # 10240 字节，块大小 1000 → 11 块
    _write(tmp_path, "big.bin", data)
    other = b"zzz"
    _write(tmp_path, "other.bin", b"yyy")  # 大小一致但哈希不符
    seen: list[int] = []
    manifest = _manifest(_entry("big.bin", data), _entry("other.bin", other))
    result = await verify_model_files(
        tmp_path, manifest, progress=seen.append, chunk_size=1000
    )
    assert result.passed == ("big.bin",) and result.corrupted == ("other.bin",)
    assert seen == sorted(seen) and len(seen) >= 11
    assert seen[-1] == manifest.total_size


async def test_part_files_and_unlisted_files_untouched(tmp_path: Path) -> None:
    data = b"model"
    _write(tmp_path, "m.bin", b"MODEL")  # 哈希不符
    _write(tmp_path, "m.bin.part", b"partial")
    _write(tmp_path, "extra.txt", b"not in manifest")
    _write(tmp_path, MANIFEST_FILENAME, b"{}")
    await verify_model_files(tmp_path, _manifest(_entry("m.bin", data)))
    assert not (tmp_path / "m.bin").exists()
    assert (tmp_path / "m.bin.part").exists()
    assert (tmp_path / "extra.txt").exists()
    assert (tmp_path / MANIFEST_FILENAME).exists()


@pytest.mark.parametrize(
    "bad_path",
    [
        "../outside.bin",
        "sub/../../outside.bin",
        "..\\outside.bin",
        "/etc/passwd",
        "\\windows\\system32\\x",
        "C:/Windows/x.bin",
        "C:\\Windows\\x.bin",
        "",
        MANIFEST_FILENAME,
    ],
)
async def test_unsafe_manifest_path_rejected_before_any_work(
    tmp_path: Path, bad_path: str
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    victim = _write(tmp_path, "outside.bin", b"victim")  # 模型目录之外
    corrupt = _write(model_dir, "ok.bin", b"corrupt")
    manifest = _manifest(
        _entry("ok.bin", b"expected"), ManifestFile(bad_path, 6, None)
    )
    with pytest.raises(UnsafeManifestPathError):
        await verify_model_files(model_dir, manifest)
    # 整体拒绝：包括合法项在内都没有被校验或删除
    assert victim.exists() and corrupt.exists()


async def test_symlink_escaping_model_dir_rejected(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = _write(outside, "v.bin", b"victim")
    try:
        (model_dir / "link").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("当前环境不允许创建符号链接")
    with pytest.raises(UnsafeManifestPathError):
        await verify_model_files(model_dir, _manifest(ManifestFile("link/v.bin", 99, None)))
    assert victim.exists()


async def test_external_cancel_event_deletes_nothing(tmp_path: Path) -> None:
    data = b"q" * 5000
    bad = _write(tmp_path, "bad.bin", b"w" * 5000)  # 哈希不符，正常会被删除
    _write(tmp_path, "z.bin", data)
    cancel = threading.Event()

    def on_progress(done: int) -> None:
        cancel.set()  # 第一块读完后取消

    manifest = _manifest(_entry("bad.bin", data), _entry("z.bin", data))
    with pytest.raises(VerificationCancelled):
        await verify_model_files(
            tmp_path, manifest, progress=on_progress, cancel=cancel, chunk_size=1000
        )
    assert bad.exists() and (tmp_path / "z.bin").exists()


async def test_precancelled_event_deletes_nothing(tmp_path: Path) -> None:
    bad = _write(tmp_path, "bad.bin", b"short")
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(VerificationCancelled):
        await verify_model_files(
            tmp_path, _manifest(_entry("bad.bin", b"longer content")), cancel=cancel
        )
    assert bad.exists()


async def test_task_cancellation_deletes_nothing(tmp_path: Path) -> None:
    data = b"k" * 4000
    bad = _write(tmp_path, "bad.bin", b"j" * 4000)
    started = threading.Event()
    release = threading.Event()

    def on_progress(done: int) -> None:
        started.set()
        release.wait(5)  # 让工作线程停在校验中途

    task = asyncio.create_task(
        verify_model_files(
            tmp_path, _manifest(_entry("bad.bin", data)), progress=on_progress, chunk_size=1000
        )
    )
    assert await asyncio.to_thread(started.wait, 5)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.2)  # 给工作线程收尾的时间
    assert bad.exists()


async def test_result_helpers() -> None:
    r = VerifyResult(passed=("a",), corrupted=("b",), missing=("c",))
    assert not r.ok and r.failed_files == ("b", "c")
    assert VerifyResult(passed=("a",), corrupted=(), missing=()).ok
