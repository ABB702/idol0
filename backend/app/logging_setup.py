"""按自然日日志、脱敏过滤与保留策略（需求 20.1、20.2、20.8、2.12）。

- 日志文件：``backend-YYYY-MM-DD.log``，按本地时区的自然日切换。
- 行格式：``YYYY-MM-DD HH:MM:SS.mmm [LEVEL] component: message``，LEVEL 仅 ERROR / WARN / INFO。
- 保留：启动时与自然日切换时，保留包含当日在内最近 14 个自然日的文件。
- 写入失败：捕获 ``OSError``，置 ``log_write_ok=False``，不影响请求处理。
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Iterable
from datetime import date, datetime, timedelta
from os import PathLike, fspath
from pathlib import Path, PurePath
from typing import IO, TypeVar

from app.redact import redact_text

LOG_RETENTION_DAYS = 14
LOG_FILE_PREFIX = "backend-"
LOG_FILE_SUFFIX = ".log"

# 严格匹配 ASCII 数字，避免 Unicode 数字被当作日期
_LOG_NAME_RE = re.compile(r"backend-([0-9]{4})-([0-9]{2})-([0-9]{2})\.log")

# 可注入时钟：返回带本地时区信息的当前时间
Clock = Callable[[], datetime]
# 写入失败通知：参数为失败原因；仅在"正常 → 失败"转换时调用一次
WriteFailureCallback = Callable[[str], None]

_P = TypeVar("_P", str, PurePath, PathLike)


def local_now() -> datetime:
    """默认时钟：带本地时区的当前时间。"""
    return datetime.now().astimezone()


def log_file_name(day: date) -> str:
    """某自然日对应的日志文件名。"""
    return f"{LOG_FILE_PREFIX}{day:%Y-%m-%d}{LOG_FILE_SUFFIX}"


def parse_log_date(name: str | PathLike) -> date | None:
    """从文件名（可带目录）解析日志日期；不符合命名规则或日期非法时返回 None。"""
    base = PurePath(fspath(name)).name
    m = _LOG_NAME_RE.fullmatch(base)
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def retention_cutoff(today: date, days: int = LOG_RETENTION_DAYS) -> date:
    """最早应保留的日期：``today - (days - 1)``。早于该日期者应删除。"""
    return today - timedelta(days=days - 1)


def prune_logs(files: Iterable[_P], today: date, days: int = LOG_RETENTION_DAYS) -> list[_P]:
    """纯函数：返回 ``files`` 中应被删除的文件（保持输入顺序与原对象类型）。

    保留包含 ``today`` 在内最近 ``days``（默认 14）个自然日的文件，即日期早于
    ``today - (days-1)`` 的文件应删除。不符合 ``backend-YYYY-MM-DD.log`` 命名的文件
    以及日期晚于 ``today`` 的文件（时钟回拨等情况）一律不删，避免误删。
    """
    cutoff = retention_cutoff(today, days)
    doomed: list[_P] = []
    for f in files:
        d = parse_log_date(f)
        if d is not None and d < cutoff:
            doomed.append(f)
    return doomed


class LogFormatter(logging.Formatter):
    """``YYYY-MM-DD HH:MM:SS.mmm [LEVEL] component: message``。"""

    @staticmethod
    def level_name(levelno: int) -> str:
        if levelno >= logging.ERROR:
            return "ERROR"
        if levelno >= logging.WARNING:
            return "WARN"
        return "INFO"

    def format(self, record: logging.LogRecord) -> str:
        # DailyFileHandler 会把注入时钟读到的时间放在 record 上，保证文件日期与时间戳同源
        when: datetime | None = getattr(record, "idol0_time", None)
        if when is None:
            when = datetime.fromtimestamp(record.created).astimezone()
        stamp = f"{when:%Y-%m-%d %H:%M:%S}.{when.microsecond // 1000:03d}"
        line = f"{stamp} [{self.level_name(record.levelno)}] {record.name}: {record.getMessage()}"
        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            line = f"{line}\n{record.exc_text}"
        if record.stack_info:
            line = f"{line}\n{self.formatStack(record.stack_info)}"
        return line


class RedactFilter(logging.Filter):
    """写入前对消息、参数、异常堆栈脱敏。

    ``known_keys`` 可为可迭代对象、返回可迭代对象的可调用对象，或 None（使用
    ``app.redact.set_known_api_keys`` 登记的全局集合）。须挂在 handler 上
    （logger 上的 filter 不作用于子 logger 的记录）。
    """

    def __init__(self, known_keys: Iterable[str] | Callable[[], Iterable[str]] | None = None) -> None:
        super().__init__()
        self._known_keys = known_keys

    def _keys(self) -> Iterable[str] | None:
        k = self._known_keys
        if k is None:
            return None
        return k() if callable(k) else k

    def filter(self, record: logging.LogRecord) -> bool:
        keys = self._keys()
        try:
            message = record.getMessage()
        except Exception:  # 格式化参数不匹配时退化为原始内容，仍需脱敏
            message = f"{record.msg} {record.args}"
        record.msg = redact_text(message, keys)
        record.args = None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact_text(record.exc_text, keys)
        if record.stack_info:
            record.stack_info = redact_text(record.stack_info, keys)
        return True


class DailyFileHandler(logging.Handler):
    """按本地自然日写入 ``backend-YYYY-MM-DD.log`` 的处理器。

    - 每次写入用注入时钟取当前日期，日期变化则关闭旧文件、打开新文件并触发清理。
    - 写入/打开文件时的 ``OSError`` 被捕获：``log_write_ok`` 置 False、记录 ``last_error``，
      仅在"正常 → 失败"转换时调用一次 ``on_write_failure``（回调在 handler 锁内执行，
      应当非阻塞，异常会被吞掉）。后续写入成功会恢复 ``log_write_ok``。
    """

    def __init__(
        self,
        log_dir: str | PathLike,
        *,
        clock: Clock | None = None,
        on_write_failure: WriteFailureCallback | None = None,
        retention_days: int = LOG_RETENTION_DAYS,
        level: int = logging.INFO,
    ) -> None:
        super().__init__(level)
        self.log_dir = Path(log_dir)
        self._clock: Clock = clock or local_now
        self._on_write_failure = on_write_failure
        self._retention_days = retention_days
        self._stream: IO[str] | None = None
        self._stream_date: date | None = None
        self._pruned_date: date | None = None
        self._ok = True
        self._last_error: str | None = None
        self._state_lock = threading.Lock()
        self.setFormatter(LogFormatter())

    # ---- 状态 ----
    @property
    def log_write_ok(self) -> bool:
        return self._ok

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def current_log_path(self) -> Path:
        return self.log_dir / log_file_name(self._clock().date())

    # ---- 清理 ----
    def prune(self, today: date | None = None) -> list[Path]:
        """删除超出保留期的日志文件，返回实际删除的路径；单个文件失败则跳过。"""
        today = today or self._clock().date()
        self._pruned_date = today
        try:
            files = [p for p in self.log_dir.iterdir() if p.is_file()]
        except OSError:
            return []
        removed: list[Path] = []
        for p in prune_logs(files, today, self._retention_days):
            try:
                p.unlink()
                removed.append(p)
            except OSError:
                pass
        return removed

    # ---- 写入 ----
    def _close_stream(self) -> None:
        stream, self._stream, self._stream_date = self._stream, None, None
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass

    def _set_failure(self, exc: OSError) -> None:
        reason = str(exc) or exc.__class__.__name__
        was_ok = self._ok
        self._ok = False
        self._last_error = reason
        if was_ok and self._on_write_failure is not None:
            try:
                self._on_write_failure(reason)
            except Exception:
                pass

    def emit(self, record: logging.LogRecord) -> None:
        try:
            now = self._clock()
            today = now.date()
            record.idol0_time = now
            line = self.format(record)
            # 日期切换（含首次写入）触发清理
            if self._pruned_date != today:
                self.prune(today)
            try:
                if self._stream is None or self._stream_date != today:
                    self._close_stream()
                    self.log_dir.mkdir(parents=True, exist_ok=True)
                    self._stream = open(
                        self.log_dir / log_file_name(today), "a", encoding="utf-8", newline="\n"
                    )
                    self._stream_date = today
                self._stream.write(line + "\n")
                self._stream.flush()
            except OSError as exc:
                self._close_stream()
                self._set_failure(exc)
                return
            if not self._ok:
                self._ok = True
                self._last_error = None
        except Exception:
            self.handleError(record)

    def close(self) -> None:
        self.acquire()
        try:
            self._close_stream()
        finally:
            self.release()
        super().close()


_installed: DailyFileHandler | None = None
_install_lock = threading.Lock()


def setup_logging(
    log_dir: str | PathLike,
    *,
    clock: Clock | None = None,
    on_write_failure: WriteFailureCallback | None = None,
    known_keys: Iterable[str] | Callable[[], Iterable[str]] | None = None,
    level: int = logging.INFO,
    logger: logging.Logger | None = None,
) -> DailyFileHandler:
    """在根 logger（或指定 logger）上安装 DailyFileHandler + RedactFilter，并执行启动清理。

    重复调用会替换此前安装的处理器。``httpx`` / ``openai`` / ``httpcore`` 的日志级别固定为
    WARNING，避免调试日志泄露请求头。
    """
    global _installed
    target = logger or logging.getLogger()
    handler = DailyFileHandler(log_dir, clock=clock, on_write_failure=on_write_failure, level=level)
    handler.addFilter(RedactFilter(known_keys))
    with _install_lock:
        if _installed is not None:
            target.removeHandler(_installed)
            _installed.close()
        target.addHandler(handler)
        if target.level == logging.NOTSET or target.level > level:
            target.setLevel(level)
        _installed = handler
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    handler.acquire()
    try:
        handler.prune()
    finally:
        handler.release()
    return handler


def uninstall_logging(logger: logging.Logger | None = None) -> None:
    """移除并关闭 :func:`setup_logging` 安装的处理器（应用关闭时调用；未安装时无操作）。"""
    global _installed
    target = logger or logging.getLogger()
    with _install_lock:
        handler, _installed = _installed, None
    if handler is not None:
        target.removeHandler(handler)
        handler.close()


def get_log_handler() -> DailyFileHandler | None:
    """返回 :func:`setup_logging` 安装的处理器（未安装时为 None）。"""
    return _installed


def is_log_write_ok() -> bool:
    """供 ``/health`` 使用；未安装处理器时视为正常。"""
    return _installed.log_write_ok if _installed is not None else True


def get_log_dir() -> Path | None:
    """供 ``GET /logs/dir`` 使用。"""
    return _installed.log_dir if _installed is not None else None
