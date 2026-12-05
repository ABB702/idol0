"""属性测试：断点续传结果与源一致（Property 47）。

用 ``httpx.MockTransport`` + 内存下载源（不访问真实网络）：
- 来源模式：range206（Hugging Face / hf-mirror：206 + Content-Range）、modelscope（200 + Content-Range）、
  norange（忽略 Range，直接返回完整文件）、badrange（206 但 Content-Range 起始字节不符）、
  range416（带 Range 一律 416）；
- 随机预置 ``.part``（源文件的任意长度前缀，含 0 与全长）与已完成文件；
- 每个文件的每次请求可在任意字节处注入中断（连接错误 / 提前结束），反复重启直到成功。

**Validates: Requirements 21.5**
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.models.downloader import DownloadError, download_model
from app.models.manifest import (
    PART_SUFFIX,
    DownloadSource,
    ManifestFile,
    ModelManifest,
)

REPO = "BAAI/bge-m3"
PATHS = ["config.json", "1_Pooling/config.json", "pytorch_model.bin"]

RANGE_MODES = ("range206", "modelscope")  # 支持从指定字节位置续传的来源
ALL_MODES = (*RANGE_MODES, "norange", "badrange", "range416")


# --------------------------------------------------------------------------- #
# 内存下载源
# --------------------------------------------------------------------------- #


class _Stream(httpx.AsyncByteStream):
    """按块输出响应体；在 ``cut`` 字节后报错或提前结束。统计实际送出的字节数。"""

    def __init__(self, server: _Server, path: str, body: bytes, cut: int | None, action: str):
        self.server, self.path, self.body, self.cut, self.action = server, path, body, cut, action

    async def __aiter__(self):
        sent = 0
        while sent < len(self.body):
            if self.cut is not None and sent >= self.cut:
                if self.action == "error":
                    raise httpx.ReadError("connection reset")
                return  # "eof"：不报错直接结束
            end = min(sent + self.server.chunk, len(self.body))
            if self.cut is not None:
                end = min(end, self.cut)
            self.server.delivered[self.path] = self.server.delivered.get(self.path, 0) + (end - sent)
            yield self.body[sent:end]
            sent = end


@dataclass(frozen=True)
class _Req:
    path: str
    range: str | None
    part_size: int  # 收到请求时磁盘上 ``.part`` 的大小


class _Server:
    def __init__(
        self,
        files: dict[str, bytes],
        mode: str,
        cuts: dict[str, list[int | None]],
        action: str,
        chunk: int,
        model_dir: Path,
    ) -> None:
        self.files, self.mode, self.cuts, self.action = files, mode, cuts, action
        self.chunk, self.model_dir = chunk, model_dir
        self.requests: list[_Req] = []
        self.delivered: dict[str, int] = {}

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "modelscope.cn":
            path = request.url.params["FilePath"]
        else:
            path = request.url.path.split("/resolve/main/", 1)[1]
        part = self.model_dir.joinpath(*path.split("/"))
        part = part.with_name(part.name + PART_SUFFIX)
        part_size = part.stat().st_size if part.is_file() else 0
        range_header = request.headers.get("range")
        self.requests.append(_Req(path, range_header, part_size))

        data = self.files[path]
        status, body, headers = 200, data, {}
        match = re.fullmatch(r"bytes=(\d+)-", range_header or "")
        if match and self.mode != "norange":
            start = int(match.group(1))
            if self.mode == "range416" or start >= len(data):
                return httpx.Response(416)
            if self.mode == "badrange":
                status = 206
                headers["content-range"] = f"bytes 0-{len(data) - 1}/{len(data)}"
            else:
                body = data[start:]
                status = 206 if self.mode == "range206" else 200
                headers["content-range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"
        headers["content-length"] = str(len(body))
        queue = self.cuts.get(path)
        cut = queue.pop(0) if queue else None
        return httpx.Response(status, headers=headers, stream=_Stream(self, path, body, cut, self.action))


# --------------------------------------------------------------------------- #
# 策略
# --------------------------------------------------------------------------- #


@st.composite
def scenarios(draw):
    names = draw(st.lists(st.sampled_from(PATHS), min_size=1, max_size=3, unique=True))
    files = {n: draw(st.binary(min_size=0, max_size=1500)) for n in names}
    # 初始本地状态：absent / partial（任意长度前缀，含 0 与全长）/ complete
    initial: dict[str, tuple[str, int]] = {}
    for n, data in files.items():
        kind = draw(st.sampled_from(["absent", "partial", "complete"]))
        k = draw(st.integers(0, len(data))) if kind == "partial" else 0
        initial[n] = (kind, k)
    # 每个文件每次请求的中断位置（None = 不中断）；用尽后不再中断，保证最终能完成
    cuts = {
        n: draw(st.lists(st.one_of(st.none(), st.integers(0, 1500)), max_size=4)) for n in names
    }
    return {
        "files": files,
        "initial": initial,
        "cuts": cuts,
        "mode": draw(st.sampled_from(ALL_MODES)),
        "action": draw(st.sampled_from(["error", "eof"])),
        "chunk": draw(st.integers(1, 400)),
        "source": draw(st.sampled_from([DownloadSource.HF_MIRROR, DownloadSource.MODELSCOPE])),
    }


# --------------------------------------------------------------------------- #
# 属性
# --------------------------------------------------------------------------- #


def _path(model_dir: Path, rel: str) -> Path:
    return model_dir.joinpath(*rel.split("/"))


def _tree(model_dir: Path) -> dict[str, bytes]:
    return {
        p.relative_to(model_dir).as_posix(): p.read_bytes()
        for p in model_dir.rglob("*")
        if p.is_file()
    }


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(sc=scenarios())
def test_resume_result_equals_source(sc) -> None:
    """P47：任意中断 / 预置 .part / 是否支持 Range 下，最终文件与源逐字节相同；
    支持 Range 时不重复传输 .part 已有字节；已完成文件不重新下载。"""
    files: dict[str, bytes] = sc["files"]
    initial: dict[str, tuple[str, int]] = sc["initial"]
    mode: str = sc["mode"]

    manifest = ModelManifest(
        source=sc["source"],
        repo_id=REPO,
        files=tuple(ManifestFile(p, len(b)) for p, b in sorted(files.items())),
        fetched_at="2025-01-01T00:00:00+00:00",
    )

    with TemporaryDirectory() as tmp:
        model_dir = Path(tmp) / "model"
        # 预置本地状态
        for n, (kind, k) in initial.items():
            if kind == "absent":
                continue
            target = _path(model_dir, n)
            target.parent.mkdir(parents=True, exist_ok=True)
            if kind == "complete":
                target.write_bytes(files[n])
            else:
                target.with_name(target.name + PART_SUFFIX).write_bytes(files[n][:k])

        server = _Server(files, mode, {n: list(c) for n, c in sc["cuts"].items()}, sc["action"],
                         sc["chunk"], model_dir)

        async def run() -> int:
            # 每次失败后"重启"（模拟暂停 / 断网 / 关闭后继续）；中断用尽后必然成功
            max_attempts = sum(len(c) for c in sc["cuts"].values()) + 3
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(server), follow_redirects=True
            ) as client:
                for attempt in range(1, max_attempts + 1):
                    try:
                        await download_model(model_dir, manifest, client=client)
                        return attempt
                    except DownloadError:
                        continue
            raise AssertionError(f"{max_attempts} 次重启后仍未下载完成")

        asyncio.run(run())

        # 1) 最终文件与源逐字节相同，且没有残留 .part
        assert _tree(model_dir) == files

        # 2) 已完成（预置）文件、0 字节文件、.part 已满的文件从不发起请求
        requested = {r.path for r in server.requests}
        for n, (kind, k) in initial.items():
            if kind == "complete" or len(files[n]) == 0 or (kind == "partial" and k == len(files[n])):
                assert n not in requested, (n, kind, k)

        # 3) 来源支持续传时：每次请求都从 .part 现有字节处开始，且每个字节只传输一次
        if mode in RANGE_MODES:
            for r in server.requests:
                assert r.part_size < len(files[r.path])
                expected = f"bytes={r.part_size}-" if r.part_size > 0 else None
                assert r.range == expected, r
            for n, data in files.items():
                kind, k = initial[n]
                already = len(data) if kind == "complete" else k
                assert server.delivered.get(n, 0) == len(data) - already, (n, kind, k)
