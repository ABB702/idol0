"""属性测试：文件校验（Property 48）。

对任意文件内容与清单项：校验通过当且仅当大小一致，且清单提供了 SHA-256 时哈希也一致
（未提供则只比对大小）；对已通过校验的文件翻转任意一个字节后校验失败，失败的文件被删除，
其余已通过校验的文件保留。

只使用临时目录里的小文件，不接触真实模型目录。"模型状态为文件损坏"由 Model_Manager 依据
`VerifyResult.ok` 设置，见 tests/unit/test_model_manager.py。

**Validates: Requirements 21.8, 21.9**
"""

from __future__ import annotations

import asyncio
import hashlib
import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from app.models.manifest import DownloadSource, ManifestFile, ModelManifest
from app.models.verifier import verify_model_files

# 每个文件的变体：
#   ok          本地内容与清单完全一致
#   size_diff   本地内容长度与清单不同（追加或截断）
#   flip        本地内容与清单等长，但有一个字节不同
#   missing     本地不存在
VARIANTS = ("ok", "size_diff", "flip", "missing")

_content = st.binary(min_size=0, max_size=64)


@st.composite
def _cases(draw):
    """生成若干文件：(相对路径, 清单内容, 变体, 是否提供哈希, 变体参数)。"""
    n = draw(st.integers(min_value=1, max_value=6))
    names = draw(
        st.lists(
            st.sampled_from(["a.bin", "b.json", "c.pt", "sub/d.json", "sub/e.bin", "f.model"]),
            min_size=n,
            max_size=n,
            unique=True,
        )
    )
    cases = []
    for name in names:
        variant = draw(st.sampled_from(VARIANTS))
        with_hash = draw(st.booleans())
        data = draw(_content)
        if variant == "flip" and not data:
            variant = "size_diff"  # 空文件没有可翻转的字节
        extra = draw(st.binary(min_size=1, max_size=8))  # size_diff：追加的字节
        cut = draw(st.integers(min_value=0, max_value=63))  # size_diff：截断到的长度
        pos = draw(st.integers(min_value=0, max_value=63))  # flip：翻转的位置
        mask = draw(st.integers(min_value=1, max_value=255))  # flip：异或掩码
        cases.append((name, data, variant, with_hash, (extra, cut, pos, mask)))
    return cases


def _local_content(data: bytes, variant: str, params: tuple) -> bytes | None:
    extra, cut, pos, mask = params
    if variant == "ok":
        return data
    if variant == "missing":
        return None
    if variant == "size_diff":
        # 截断（严格变短）或追加，两种方式都保证长度与清单不同
        return data[: cut % len(data)] if data and cut % 2 == 0 else data + extra
    flipped = bytearray(data)
    flipped[pos % len(data)] ^= mask
    return bytes(flipped)


def _manifest(entries: list[ManifestFile]) -> ModelManifest:
    return ModelManifest(
        source=DownloadSource.MODELSCOPE,
        repo_id="BAAI/test",
        files=tuple(entries),
        fetched_at="2025-01-01T00:00:00+00:00",
    )


def _run(coro):
    return asyncio.run(coro)


@settings(max_examples=100, deadline=None)
@given(cases=_cases(), chunk_size=st.integers(min_value=1, max_value=32))
def test_p48_verify_passes_iff_size_and_hash_match(cases, chunk_size):
    """校验结果与"大小一致且（有哈希时）哈希一致"的预言一致；失败文件被删除，其余保留。"""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        entries: list[ManifestFile] = []
        expect_pass: list[str] = []
        expect_corrupt: list[str] = []
        expect_missing: list[str] = []
        local_bytes: dict[str, bytes | None] = {}

        for name, data, variant, with_hash, params in cases:
            sha = hashlib.sha256(data).hexdigest() if with_hash else None
            entries.append(ManifestFile(name, len(data), sha))
            local = _local_content(data, variant, params)
            local_bytes[name] = local
            if local is not None:
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(local)
            # 预言：只依赖"本地内容 vs 清单"，不复用被测代码的判断
            if local is None:
                expect_missing.append(name)
            elif len(local) != len(data):
                expect_corrupt.append(name)
            elif sha is not None and hashlib.sha256(local).hexdigest() != sha:
                expect_corrupt.append(name)
            else:
                expect_pass.append(name)

        # 清单外的文件与 .part 文件既不校验也不删除
        (root / "unrelated.txt").write_bytes(b"keep")
        (root / "a.bin.part").write_bytes(b"partial")

        result = _run(verify_model_files(root, _manifest(entries), chunk_size=chunk_size))

        assert list(result.passed) == expect_pass
        assert list(result.corrupted) == expect_corrupt
        assert list(result.missing) == expect_missing
        assert result.undeleted == ()
        assert result.ok == (not expect_corrupt and not expect_missing)

        for name in expect_corrupt:
            assert not (root / name).exists(), f"损坏文件应被删除：{name}"
        for name in expect_pass:
            assert (root / name).read_bytes() == local_bytes[name], f"通过的文件应保留：{name}"
        assert (root / "unrelated.txt").read_bytes() == b"keep"
        assert (root / "a.bin.part").read_bytes() == b"partial"


@settings(max_examples=100, deadline=None)
@given(
    files=st.lists(
        st.tuples(st.binary(min_size=1, max_size=64), st.booleans()),
        min_size=1,
        max_size=5,
    ),
    target_idx=st.integers(min_value=0, max_value=4),
    pos=st.integers(min_value=0, max_value=63),
    mask=st.integers(min_value=1, max_value=255),
)
def test_p48_flipping_any_byte_of_a_passing_file_fails_verification(files, target_idx, pos, mask):
    """已通过校验的全部文件：先校验通过；翻转其中一个文件的任意一个字节后，
    提供哈希的文件校验失败并被删除，其余文件保留；未提供哈希的文件（大小未变）仍通过。"""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        entries: list[ManifestFile] = []
        for i, (data, with_hash) in enumerate(files):
            name = f"f{i}.bin"
            (root / name).write_bytes(data)
            sha = hashlib.sha256(data).hexdigest() if with_hash else None
            entries.append(ManifestFile(name, len(data), sha))
        manifest = _manifest(entries)

        first = _run(verify_model_files(root, manifest))
        assert first.ok
        assert list(first.passed) == [e.path for e in entries]

        idx = target_idx % len(files)
        victim = entries[idx]
        data = bytearray((root / victim.path).read_bytes())
        data[pos % len(data)] ^= mask
        (root / victim.path).write_bytes(bytes(data))
        others = {e.path: (root / e.path).read_bytes() for e in entries if e is not victim}

        second = _run(verify_model_files(root, manifest))

        if victim.sha256 is not None:
            assert not second.ok
            assert list(second.corrupted) == [victim.path]
            assert not (root / victim.path).exists()
            assert list(second.passed) == [e.path for e in entries if e is not victim]
        else:
            # 来源未提供哈希：只比对大小，等长的内容改动不会被发现
            assert second.ok
            assert list(second.passed) == [e.path for e in entries]
            assert (root / victim.path).read_bytes() == bytes(data)
        for path, content in others.items():
            assert (root / path).read_bytes() == content
