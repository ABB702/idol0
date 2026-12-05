"""下载器单元测试：用 httpx.MockTransport 实现内存下载源，不访问网络。

需求 21.2 ~ 21.7。正式的属性测试（P47）属于任务 7.4，此处不包含。
"""

from __future__ import annotations

import asyncio
import errno
import random
import re
import time
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
import pytest_asyncio

from app.models import downloader
from app.models.downloader import (
    CATEGORY_DISK_WRITE,
    CATEGORY_SOURCE_ERROR,
    CATEGORY_TIMEOUT,
    CATEGORY_UNREACHABLE,
    DownloadError,
    DownloadProgress,
    InsufficientDiskSpaceError,
    ProgressTracker,
    bytes_to_mb,
    check_disk_space,
    discard_partial_files,
    download_file,
    download_model,
    parse_content_range,
    remaining_bytes,
)
from app.models.manifest import (
    PART_SUFFIX,
    DownloadSource,
    ManifestFetchError,
    ManifestFile,
    ModelManifest,
)

REPO = "BAAI/bge-m3"
CDN_HOST = "cdn.test"
HOSTS = {
    DownloadSource.MODELSCOPE: "modelscope.cn",
    DownloadSource.HF_MIRROR: "hf-mirror.com",
    DownloadSource.HUGGINGFACE: "huggingface.co",
}


def _data(seed: int, size: int) -> bytes:
    return random.Random(seed).randbytes(size)


FILES: dict[str, bytes] = {
    "1_Pooling/config.json": _data(1, 120),
    "config.json": _data(2, 300),
    "pytorch_model.bin": _data(3, 5000),
}


def make_manifest(
    source: DownloadSource = DownloadSource.HF_MIRROR, files: dict[str, bytes] | None = None
) -> ModelManifest:
    files = FILES if files is None else files
    return ModelManifest(
        source=source,
        repo_id=REPO,
        files=tuple(ManifestFile(p, len(b)) for p, b in sorted(files.items())),
        fetched_at="2025-01-01T00:00:00+00:00",
    )


# --------------------------------------------------------------------------- #
# 内存下载源
# --------------------------------------------------------------------------- #


@dataclass
class Req:
    host: str
    path: str
    range: str | None


class _Stream(httpx.AsyncByteStream):
    """按块输出响应体；可在指定字节数后报错 / 提前结束 / 卡住，并可逐块延迟。"""

    def __init__(self, body: bytes, chunk: int, cut: int | None, action: str, delay: float):
        self.body, self.chunk, self.cut, self.action, self.delay = body, chunk, cut, action, delay

    async def __aiter__(self):
        sent = 0
        while sent < len(self.body):
            if self.cut is not None and sent >= self.cut:
                if self.action == "error":
                    raise httpx.ReadError("connection reset")
                if self.action == "stall":
                    await asyncio.sleep(3600)
                return  # "eof"：不报错直接结束
            if self.delay:
                await asyncio.sleep(self.delay)
            end = min(sent + self.chunk, len(self.body))
            if self.cut is not None:
                end = min(end, self.cut)
            yield self.body[sent:end]
            sent = end


class FakeServer:
    """host 级别的模式：range206（HF 风格）、modelscope（200 + Content-Range）、
    norange（忽略 Range）、badrange（206 但 Content-Range 起始字节不对）。"""

    def __init__(self, files: dict[str, bytes]):
        self.files = files
        self.modes: dict[str, str] = {}
        self.requests: list[Req] = []
        self.cuts: dict[str, list[int]] = {}  # 路径 → 每次请求的中断位置（依次消费）
        self.cut_action = "error"
        self.chunk = 100
        self.delay = 0.0
        self.error_status: int | None = None
        self.raise_exc: Exception | None = None
        self.redirect_hf_mirror = False

    def set_mode(self, source: DownloadSource, mode: str) -> None:
        self.modes[HOSTS[source]] = mode

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "modelscope.cn":
            path = request.url.params["FilePath"]
        elif host == CDN_HOST:
            path = request.url.path.removeprefix("/files/")
        else:
            path = request.url.path.split("/resolve/main/", 1)[1]
        self.requests.append(Req(host, path, request.headers.get("range")))

        if self.raise_exc is not None:
            raise self.raise_exc
        if self.error_status is not None:
            return httpx.Response(self.error_status)
        if host == "hf-mirror.com" and self.redirect_hf_mirror:
            return httpx.Response(302, headers={"location": f"https://{CDN_HOST}/files/{path}"})

        data = self.files[path]
        mode = "range206" if host == CDN_HOST else self.modes.get(host, "range206")
        headers: dict[str, str] = {}
        status, body = 200, data
        match = re.fullmatch(r"bytes=(\d+)-", request.headers.get("range", ""))
        if match and mode != "norange":
            start = int(match.group(1))
            if start >= len(data):
                return httpx.Response(416)
            body = data[start:]
            if mode == "badrange":
                status = 206
                headers["content-range"] = f"bytes 0-{len(data) - 1}/{len(data)}"
                body = data
            else:
                status = 206 if mode == "range206" else 200
                headers["content-range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"
        headers["content-length"] = str(len(body))
        cuts = self.cuts.get(path)
        cut = cuts.pop(0) if cuts else None
        stream = _Stream(body, self.chunk, cut, self.cut_action, self.delay)
        return httpx.Response(status, headers=headers, stream=stream)

    def hits(self, path: str | None = None) -> list[Req]:
        return [r for r in self.requests if path is None or r.path == path]


@pytest.fixture
def server() -> FakeServer:
    return FakeServer(FILES)


@pytest_asyncio.fixture
async def client(server: FakeServer):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(server), follow_redirects=True
    ) as c:
        yield c


def read_tree(model_dir: Path) -> dict[str, bytes]:
    return {
        p.relative_to(model_dir).as_posix(): p.read_bytes()
        for p in model_dir.rglob("*")
        if p.is_file()
    }


# --------------------------------------------------------------------------- #
# 纯函数与进度统计
# --------------------------------------------------------------------------- #


def test_failure_categories_match_manifest_categories():
    assert CATEGORY_UNREACHABLE == ManifestFetchError.CATEGORY_UNREACHABLE
    assert CATEGORY_TIMEOUT == ManifestFetchError.CATEGORY_TIMEOUT
    assert CATEGORY_SOURCE_ERROR == ManifestFetchError.CATEGORY_SOURCE_ERROR
    assert CATEGORY_DISK_WRITE == "磁盘写入失败"


def test_parse_content_range():
    assert parse_content_range("bytes 100-999/1000") == (100, 999, 1000)
    assert parse_content_range("bytes 0-9/*") == (0, 9, None)
    assert parse_content_range("bytes */1000") is None
    assert parse_content_range("garbage") is None
    assert parse_content_range(None) is None


def test_bytes_to_mb_one_decimal():
    assert bytes_to_mb(1024 * 1024) == 1.0
    assert bytes_to_mb(1536 * 1024) == 1.5
    assert bytes_to_mb(0) == 0.0


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


MB = 1024 * 1024


def test_tracker_speed_uses_elapsed_time_before_three_seconds():
    clock = FakeClock()
    tracker = ProgressTracker(100 * MB, clock=clock)
    clock.t = 1.0
    tracker.add(6 * MB)
    clock.t = 2.0
    snap = tracker.snapshot()
    assert snap.speed_bytes_per_s == pytest.approx(3 * MB)
    assert snap.speed_mb_s == 3.0


def test_tracker_speed_is_average_over_last_three_seconds():
    clock = FakeClock()
    tracker = ProgressTracker(100 * MB, clock=clock)
    clock.t = 1.0
    tracker.add(6 * MB)  # 在窗口之外
    clock.t = 9.0
    tracker.add(3 * MB)
    clock.t = 10.0
    snap = tracker.snapshot()
    assert snap.speed_mb_s == 1.0  # 最近 3 秒只收到 3 MB
    clock.t = 20.0
    assert tracker.snapshot().speed_bytes_per_s == 0.0  # 久无数据


def test_tracker_percent_one_decimal_and_discard():
    tracker = ProgressTracker(3, initial_bytes=1, clock=FakeClock())
    assert tracker.snapshot().percent == 33.3
    tracker.add(2)
    assert tracker.snapshot().percent == 100.0
    tracker.discard(2)
    snap = tracker.snapshot()
    assert snap.downloaded_bytes == 1
    assert ProgressTracker(0, clock=FakeClock()).snapshot().percent == 100.0


def test_check_disk_space_and_message(tmp_path: Path):
    Usage = namedtuple("Usage", "total used free")
    with pytest.raises(InsufficientDiskSpaceError) as info:
        check_disk_space(
            tmp_path / "not" / "created", 10 * MB, disk_usage=lambda _p: Usage(0, 0, int(4.5 * MB))
        )
    assert info.value.required_mb == 10.0
    assert info.value.available_mb == 4.5
    assert "10.0 MB" in str(info.value) and "4.5 MB" in str(info.value)
    # 恰好够用时通过
    check_disk_space(tmp_path, 10 * MB, disk_usage=lambda _p: Usage(0, 0, 10 * MB))


# --------------------------------------------------------------------------- #
# 全新下载与跳过
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "source", [DownloadSource.MODELSCOPE, DownloadSource.HF_MIRROR, DownloadSource.HUGGINGFACE]
)
async def test_fresh_download_creates_subdirs_and_matches_source(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient, source: DownloadSource
):
    result = await download_model(tmp_path / "m", make_manifest(source), client=client)

    assert read_tree(tmp_path / "m") == FILES  # 含 1_Pooling/config.json，且没有 .part 残留
    assert set(result.downloaded_files) == set(FILES)
    assert result.skipped_files == ()
    assert result.bytes_received == sum(len(b) for b in FILES.values())
    assert all(r.range is None for r in server.requests)
    assert {r.host for r in server.requests} == {HOSTS[source]}


async def test_completed_files_are_skipped(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    model_dir = tmp_path / "m"
    await download_model(model_dir, make_manifest(), client=client)
    server.requests.clear()

    result = await download_model(model_dir, make_manifest(), client=client)

    assert server.requests == []
    assert result.downloaded_files == ()
    assert set(result.skipped_files) == set(FILES)
    assert result.bytes_received == 0


async def test_wrong_size_target_is_downloaded_again(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    model_dir = tmp_path / "m"
    (model_dir).mkdir()
    (model_dir / "config.json").write_bytes(b"short")

    result = await download_model(model_dir, make_manifest(), client=client)

    assert (model_dir / "config.json").read_bytes() == FILES["config.json"]
    assert "config.json" in result.downloaded_files
    assert server.hits("config.json")[0].range is None  # 目标文件本身不当作 .part 续传


async def test_rejects_path_escaping_model_dir(tmp_path: Path, client: httpx.AsyncClient):
    bad = ManifestFile("../evil.bin", 3)
    with pytest.raises(DownloadError) as info:
        await download_file(client, DownloadSource.HF_MIRROR, REPO, bad, tmp_path / "m")
    assert info.value.category == CATEGORY_SOURCE_ERROR
    assert not (tmp_path / "evil.bin").exists()


# --------------------------------------------------------------------------- #
# 断点续传
# --------------------------------------------------------------------------- #

BIG = "pytorch_model.bin"


def big_manifest(source: DownloadSource) -> ModelManifest:
    return make_manifest(source, {BIG: FILES[BIG]})


@pytest.mark.parametrize(
    "source", [DownloadSource.HF_MIRROR, DownloadSource.MODELSCOPE], ids=["206", "200+Content-Range"]
)
async def test_resume_after_interrupt_is_byte_identical_and_not_retransferred(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient, source: DownloadSource
):
    model_dir = tmp_path / "m"
    server.set_mode(source, "range206" if source is DownloadSource.HF_MIRROR else "modelscope")
    server.cuts[BIG] = [1200]

    with pytest.raises(DownloadError) as info:
        await download_model(model_dir, big_manifest(source), client=client)
    assert info.value.category == CATEGORY_UNREACHABLE
    part = model_dir / (BIG + PART_SUFFIX)
    assert part.stat().st_size == 1200
    assert not (model_dir / BIG).exists()

    result = await download_model(model_dir, big_manifest(source), client=client)

    assert server.hits(BIG)[-1].range == "bytes=1200-"
    assert result.bytes_received == len(FILES[BIG]) - 1200
    assert (model_dir / BIG).read_bytes() == FILES[BIG]
    assert not part.exists()


async def test_resume_survives_several_interruptions(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    model_dir = tmp_path / "m"
    server.cuts[BIG] = [500, 900, 1]
    manifest = big_manifest(DownloadSource.HF_MIRROR)

    for _ in range(3):
        with pytest.raises(DownloadError):
            await download_model(model_dir, manifest, client=client)
    assert (model_dir / (BIG + PART_SUFFIX)).stat().st_size == 500 + 900 + 1
    await download_model(model_dir, manifest, client=client)

    assert (model_dir / BIG).read_bytes() == FILES[BIG]
    assert [r.range for r in server.hits(BIG)] == [None, "bytes=500-", "bytes=1400-", "bytes=1401-"]


async def test_source_without_range_support_restarts_from_scratch(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    model_dir = tmp_path / "m"
    server.set_mode(DownloadSource.HF_MIRROR, "norange")
    server.cuts[BIG] = [1200]
    manifest = big_manifest(DownloadSource.HF_MIRROR)
    with pytest.raises(DownloadError):
        await download_model(model_dir, manifest, client=client)

    progress: list[DownloadProgress] = []
    result = await download_model(model_dir, manifest, client=client, progress=progress.append)

    assert server.hits(BIG)[-1].range == "bytes=1200-"  # 尝试过续传，但来源忽略了 Range
    assert result.bytes_received == len(FILES[BIG])  # 整个文件重新传输
    assert (model_dir / BIG).read_bytes() == FILES[BIG]
    assert len(server.hits(BIG)) == 2  # 同一次响应直接用作完整文件，不额外多请求一次
    assert progress[0].downloaded_bytes == 1200
    assert progress[-1].downloaded_bytes == len(FILES[BIG])


async def test_range_response_with_wrong_start_triggers_clean_restart(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    model_dir = tmp_path / "m"
    server.set_mode(DownloadSource.HF_MIRROR, "badrange")
    server.cuts[BIG] = [700]
    manifest = big_manifest(DownloadSource.HF_MIRROR)
    with pytest.raises(DownloadError):
        await download_model(model_dir, manifest, client=client)

    await download_model(model_dir, manifest, client=client)

    assert [r.range for r in server.hits(BIG)] == [None, "bytes=700-", None]
    assert (model_dir / BIG).read_bytes() == FILES[BIG]


async def test_416_discards_part_and_retries_without_range(tmp_path: Path):
    # 清单声称 5000 字节，源上只有 3000 字节；.part 已有 4000 字节 → 416
    short = FakeServer({BIG: FILES[BIG][:3000]})
    manifest = big_manifest(DownloadSource.HF_MIRROR)
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / (BIG + PART_SUFFIX)).write_bytes(FILES[BIG][:4000])

    async with httpx.AsyncClient(transport=httpx.MockTransport(short)) as c:
        with pytest.raises(DownloadError) as info:
            await download_model(model_dir, manifest, client=c)

    assert [r.range for r in short.requests] == ["bytes=4000-", None]
    assert info.value.category == CATEGORY_UNREACHABLE  # 重来后只拿到 3000 字节，仍不完整
    assert (model_dir / (BIG + PART_SUFFIX)).stat().st_size == 3000


async def test_part_larger_than_expected_is_discarded(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / (BIG + PART_SUFFIX)).write_bytes(b"x" * (len(FILES[BIG]) + 10))

    result = await download_model(model_dir, big_manifest(DownloadSource.HF_MIRROR), client=client)

    assert server.hits(BIG)[0].range is None
    assert result.bytes_received == len(FILES[BIG])
    assert (model_dir / BIG).read_bytes() == FILES[BIG]


async def test_fully_downloaded_part_is_renamed_without_request(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / (BIG + PART_SUFFIX)).write_bytes(FILES[BIG])

    result = await download_model(model_dir, big_manifest(DownloadSource.HF_MIRROR), client=client)

    assert server.requests == []
    assert result.downloaded_files == (BIG,)
    assert (model_dir / BIG).read_bytes() == FILES[BIG]
    assert not (model_dir / (BIG + PART_SUFFIX)).exists()


async def test_redirect_to_cdn_keeps_range(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    model_dir = tmp_path / "m"
    server.redirect_hf_mirror = True
    server.cuts[BIG] = [1000]
    manifest = big_manifest(DownloadSource.HF_MIRROR)
    with pytest.raises(DownloadError):
        await download_model(model_dir, manifest, client=client)

    await download_model(model_dir, manifest, client=client)

    cdn = [r for r in server.hits(BIG) if r.host == CDN_HOST]
    assert [r.range for r in cdn] == [None, "bytes=1000-"]
    assert (model_dir / BIG).read_bytes() == FILES[BIG]


# --------------------------------------------------------------------------- #
# 失败类别
# --------------------------------------------------------------------------- #


async def _fail_category(model_dir: Path, client: httpx.AsyncClient, **kwargs) -> DownloadError:
    with pytest.raises(DownloadError) as info:
        await download_model(model_dir, big_manifest(DownloadSource.HF_MIRROR), client=client, **kwargs)
    return info.value


async def test_connect_failure_is_unreachable(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    server.raise_exc = httpx.ConnectError("no route")
    err = await _fail_category(tmp_path / "m", client)
    assert err.category == CATEGORY_UNREACHABLE
    assert err.source is DownloadSource.HF_MIRROR and err.path == BIG


async def test_httpx_timeout_is_timeout(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    server.raise_exc = httpx.ConnectTimeout("slow")
    assert (await _fail_category(tmp_path / "m", client)).category == CATEGORY_TIMEOUT


async def test_stalled_stream_times_out_and_keeps_part(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    server.cuts[BIG] = [800]
    server.cut_action = "stall"
    model_dir = tmp_path / "m"

    err = await _fail_category(model_dir, client, request_timeout=0.2)

    assert err.category == CATEGORY_TIMEOUT
    assert (model_dir / (BIG + PART_SUFFIX)).stat().st_size == 800


@pytest.mark.parametrize("status", [500, 503, 404])
async def test_http_error_status_is_source_error(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient, status: int
):
    server.error_status = status
    err = await _fail_category(tmp_path / "m", client)
    assert err.category == CATEGORY_SOURCE_ERROR
    assert str(status) in err.message


async def test_early_eof_keeps_part_as_unreachable(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    server.cuts[BIG] = [2000]
    server.cut_action = "eof"
    model_dir = tmp_path / "m"
    err = await _fail_category(model_dir, client)
    assert err.category == CATEGORY_UNREACHABLE
    assert (model_dir / (BIG + PART_SUFFIX)).stat().st_size == 2000


async def test_more_bytes_than_manifest_is_source_error(tmp_path: Path, client: httpx.AsyncClient):
    manifest = make_manifest(DownloadSource.HF_MIRROR, {BIG: FILES[BIG][:4000]})  # 清单偏小
    model_dir = tmp_path / "m"
    with pytest.raises(DownloadError) as info:
        await download_model(model_dir, manifest, client=client)
    assert info.value.category == CATEGORY_SOURCE_ERROR
    assert not (model_dir / BIG).exists()
    assert not (model_dir / (BIG + PART_SUFFIX)).exists()


async def test_part_cannot_be_opened_is_disk_write_error(
    tmp_path: Path, client: httpx.AsyncClient
):
    model_dir = tmp_path / "m"
    (model_dir / (BIG + PART_SUFFIX)).mkdir(parents=True)  # 目录占住了 .part 的位置
    err = await _fail_category(model_dir, client)
    assert err.category == CATEGORY_DISK_WRITE


async def test_rename_failure_is_disk_write_error_and_keeps_part(
    tmp_path: Path, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
):
    def full_disk(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(downloader.os, "replace", full_disk)
    model_dir = tmp_path / "m"
    err = await _fail_category(model_dir, client)
    assert err.category == CATEGORY_DISK_WRITE
    assert (model_dir / (BIG + PART_SUFFIX)).stat().st_size == len(FILES[BIG])


# --------------------------------------------------------------------------- #
# 磁盘空间
# --------------------------------------------------------------------------- #


async def test_insufficient_disk_space_rejects_before_any_request(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    Usage = namedtuple("Usage", "total used free")
    manifest = make_manifest(
        DownloadSource.HF_MIRROR, {"a.bin": bytes(6 * MB), "b.bin": bytes(4 * MB)}
    )
    model_dir = tmp_path / "m"

    with pytest.raises(InsufficientDiskSpaceError) as info:
        await download_model(
            model_dir, manifest, client=client, disk_usage=lambda _p: Usage(0, 0, int(4.5 * MB))
        )

    assert (info.value.required_mb, info.value.available_mb) == (10.0, 4.5)
    assert server.requests == []
    assert read_tree(model_dir) == {}


async def test_disk_space_check_counts_only_remaining_bytes(tmp_path: Path):
    Usage = namedtuple("Usage", "total used free")
    manifest = make_manifest(
        DownloadSource.HF_MIRROR, {"a.bin": bytes(6 * MB), "b.bin": bytes(4 * MB)}
    )
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "a.bin").write_bytes(bytes(6 * MB))  # 已完成
    (model_dir / ("b.bin" + PART_SUFFIX)).write_bytes(bytes(3 * MB))  # 剩 1 MB
    assert remaining_bytes(model_dir, manifest) == 1 * MB

    empty = FakeServer({})
    async with httpx.AsyncClient(transport=httpx.MockTransport(empty)) as c:
        with pytest.raises(InsufficientDiskSpaceError) as info:
            await download_model(
                model_dir, manifest, client=c, disk_usage=lambda _p: Usage(0, 0, MB // 2)
            )
    assert (info.value.required_mb, info.value.available_mb) == (1.0, 0.5)


# --------------------------------------------------------------------------- #
# 暂停
# --------------------------------------------------------------------------- #


async def test_cancel_stops_within_three_seconds_and_keeps_part(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    server.chunk, server.delay = 500, 0.02  # 5000 字节约 0.2 秒；把文件放大以便中途取消
    big = _data(9, 200_000)
    server.files = {BIG: big}
    manifest = make_manifest(DownloadSource.HF_MIRROR, {BIG: big})
    model_dir = tmp_path / "m"
    part = model_dir / (BIG + PART_SUFFIX)

    task = asyncio.create_task(download_model(model_dir, manifest, client=client))
    deadline = time.monotonic() + 5
    while not (part.exists() and part.stat().st_size > 0):
        assert time.monotonic() < deadline, "下载没有开始"
        await asyncio.sleep(0.01)

    started = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert time.monotonic() - started < 3

    kept = part.read_bytes()
    assert 0 < len(kept) < len(big)
    assert kept == big[: len(kept)]
    assert not (model_dir / BIG).exists()

    # 继续：从保留的字节处续传，结果与源一致
    server.delay = 0
    await download_model(model_dir, manifest, client=client)
    assert server.hits(BIG)[-1].range == f"bytes={len(kept)}-"
    assert (model_dir / BIG).read_bytes() == big


# --------------------------------------------------------------------------- #
# 切换下载源
# --------------------------------------------------------------------------- #


async def test_switch_source_keeps_finished_files_and_restarts_partial_from_scratch(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    model_dir = tmp_path / "m"
    server.cuts[BIG] = [1500]
    with pytest.raises(DownloadError):
        await download_model(model_dir, make_manifest(DownloadSource.MODELSCOPE), client=client)
    assert (model_dir / "config.json").read_bytes() == FILES["config.json"]
    assert (model_dir / (BIG + PART_SUFFIX)).stat().st_size == 1500
    server.requests.clear()

    result = await download_model(
        model_dir, make_manifest(DownloadSource.HUGGINGFACE), client=client, discard_partial=True
    )

    assert set(result.skipped_files) == {"1_Pooling/config.json", "config.json"}
    assert result.downloaded_files == (BIG,)
    assert [(r.host, r.path, r.range) for r in server.requests] == [
        (HOSTS[DownloadSource.HUGGINGFACE], BIG, None)
    ]
    assert result.bytes_received == len(FILES[BIG])
    assert read_tree(model_dir) == FILES


def test_discard_partial_files_only_touches_model_parts(tmp_path: Path):
    (tmp_path / "1_Pooling").mkdir()
    (tmp_path / "1_Pooling" / ("config.json" + PART_SUFFIX)).write_bytes(b"1")
    (tmp_path / ("pytorch_model.bin" + PART_SUFFIX)).write_bytes(b"2")
    (tmp_path / "config.json").write_bytes(b"done")
    (tmp_path / ("unrelated.tmp" + PART_SUFFIX)).write_bytes(b"3")

    assert discard_partial_files(tmp_path) == 2
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == [
        "config.json",
        "unrelated.tmp.part",
    ]
    assert discard_partial_files(tmp_path / "missing") == 0


# --------------------------------------------------------------------------- #
# 进度回调
# --------------------------------------------------------------------------- #


async def test_progress_callback_periodic_and_final(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    server.chunk, server.delay = 250, 0.01
    events: list[DownloadProgress] = []

    async def on_progress(p: DownloadProgress) -> None:  # 异步回调同样受支持
        events.append(p)

    manifest = make_manifest()
    await download_model(
        tmp_path / "m", manifest, client=client, progress=on_progress, progress_interval=0.03
    )

    total = sum(len(b) for b in FILES.values())
    assert len(events) >= 3  # 开始 + 若干次周期推送 + 完成
    assert events[0].downloaded_bytes == 0 and events[0].percent == 0.0
    assert all(e.total_bytes == total == manifest.total_size for e in events)
    sizes = [e.downloaded_bytes for e in events]
    assert sizes == sorted(sizes)
    assert any(0 < e.percent < 100 for e in events)
    last = events[-1]
    assert (last.downloaded_bytes, last.percent, last.current_file) == (total, 100.0, None)
    assert last.downloaded_mb == bytes_to_mb(total)
    assert all(e.speed_bytes_per_s >= 0 for e in events)


async def test_progress_uses_injected_clock_for_speed(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    clock = FakeClock()
    events: list[DownloadProgress] = []

    def on_progress(p: DownloadProgress) -> None:
        events.append(p)
        clock.t += 1.0  # 每次推送假时钟前进 1 秒

    await download_model(
        tmp_path / "m", make_manifest(), client=client, progress=on_progress, clock=clock
    )

    # 只有开始 / 完成两次推送：开始时 0 速度；完成时全部字节在 1 秒窗口内收到
    assert len(events) == 2
    assert events[0].speed_bytes_per_s == 0.0
    assert events[1].speed_bytes_per_s == pytest.approx(sum(len(b) for b in FILES.values()))


async def test_failing_progress_callback_does_not_break_download(
    tmp_path: Path, server: FakeServer, client: httpx.AsyncClient
):
    def broken(_p: DownloadProgress) -> None:
        raise RuntimeError("UI 已断开")

    await download_model(tmp_path / "m", make_manifest(), client=client, progress=broken)
    assert read_tree(tmp_path / "m") == FILES
