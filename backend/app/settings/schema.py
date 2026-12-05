"""设置项模型与全量校验（纯逻辑，无 I/O）。

覆盖需求 2.1/2.3/2.4/2.5/2.6、7.5、9.8、10.3、12.3、13.2、22.11。

核心入口 :func:`apply_update`：把更新请求叠加到当前设置上，对合并后的**整份**设置做校验，
一次返回全部违规字段；只要有一个字段违规，返回的新设置就是原设置（不改动已存配置）。

请求格式（嵌套字典，缺省的字段沿用当前值，列表整体替换）::

    {
      "deepseek":      {"api_key", "base_url", "model"},
      "chunking":      {"parent_max", "child_max", "overlap"},
      "retrieval":     {"top_n", "top_k", "rerank_threshold", "context_char_budget"},
      "initial_build": {"sites": {"<host>": {"path_prefix", "path_keywords", "max_depth", "max_pages"}}},
      "cleaning":      {"similarity_threshold", "noise_phrases", "tracking_params"},
      "schedule":      {"time"},
      "ui":            {"debug_display"},
    }

约定：
- 字符串类字段先去首尾空白再校验长度（长度按 Unicode 码点计），保存的是去空白后的值。
- 整数字段只接受 ``int``（拒绝 ``bool`` 与浮点数）。
- 未知字段、未知站点同样作为违规返回，避免拼写错误被静默吞掉。
- API Key 必填：合并后的 Key 为空时报 ``required``。提交值等于当前 Key 的掩码显示值时保留原 Key。
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlsplit

from app.redact import mask_api_key

# --------------------------------------------------------------------------- 常量

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

API_KEY_MAX = 256
BASE_URL_MAX = 2048
MODEL_MAX = 128

PARENT_MAX_RANGE = (500, 8000)
CHILD_MAX_RANGE = (100, 2000)
DEFAULT_PARENT_MAX = 1500
DEFAULT_CHILD_MAX = 300
DEFAULT_OVERLAP = 50

TOP_N_RANGE = (1, 100)
TOP_K_RANGE = (1, 20)
DEFAULT_TOP_N = 20
DEFAULT_TOP_K = 5
RERANK_THRESHOLD_RANGE = (0.0, 1.0)
# context_char_budget 不在需求内（设计 R14 (4)）；下限取 Parent 长度上限最大值 8000，
# 保证单个最长 Parent 总能放入上下文。
CONTEXT_CHAR_BUDGET_RANGE = (8000, 200000)
DEFAULT_CONTEXT_CHAR_BUDGET = 30000

PATH_PREFIX_MAX = 2048
KEYWORDS_MAX_ITEMS = 20
KEYWORD_MAX_LEN = 64
MAX_DEPTH_RANGE = (0, 10)
DEFAULT_MAX_DEPTH = 5

SIMILARITY_RANGE = (Decimal("0.50"), Decimal("1.00"))
DEFAULT_SIMILARITY = 0.90
NOISE_MAX_ITEMS = 200
NOISE_MAX_LEN = 100
TRACKING_MAX_ITEMS = 100
TRACKING_MAX_LEN = 64

DEFAULT_NOISE_PHRASES: tuple[str, ...] = (
    "复制代码",
    "复制",
    "上一页",
    "下一页",
    "编辑此页",
    "在 GitHub 上编辑此页",
    "Edit this page",
    "返回顶部",
)
DEFAULT_TRACKING_PARAMS: tuple[str, ...] = ("spm",)

DEFAULT_SCHEDULE_TIME = "09:00"
_TIME_RE = re.compile(r"[0-9]{2}:[0-9]{2}")


@dataclass(frozen=True)
class SiteSpec:
    """首次构建的入口站点（需求 12.1、12.2、12.3）。``key`` 即主机名。"""

    key: str
    entry_url: str
    topic: str  # "前端" 或 "ai"（需求 12.4）
    default_path_prefix: str
    default_path_keywords: tuple[str, ...]
    default_max_pages: int
    max_pages_cap: int


INITIAL_SITES: tuple[SiteSpec, ...] = (
    SiteSpec("cn.vuejs.org", "https://cn.vuejs.org/guide/best-practices/production-deployment",
             "前端", "/guide/", (), 500, 5000),
    SiteSpec("reactjs.p2hp.com", "https://reactjs.p2hp.com/docs/faq-functions.html",
             "前端", "/docs/", (), 500, 5000),
    SiteSpec("www.electronjs.org", "https://www.electronjs.org/zh/docs/latest",
             "前端", "/zh/docs/latest/", (), 500, 5000),
    SiteSpec("uniapp.dcloud.net.cn", "https://uniapp.dcloud.net.cn/",
             "前端", "/", (), 500, 5000),
    SiteSpec("docs.langchain.com", "https://docs.langchain.com/",
             "ai", "/", ("langchain", "langgraph"), 200, 200),
)
SITE_SPECS: dict[str, SiteSpec] = {s.key: s for s in INITIAL_SITES}


# --------------------------------------------------------------------------- 数据模型

@dataclass(frozen=True)
class FieldError:
    """单个违规字段。``field`` 为点分路径，站点用 ``initial_build.sites[<host>].<name>``。"""

    field: str
    code: str  # required / too_long / too_many / out_of_range / invalid_type / invalid_format / relation / unknown_field
    message: str


@dataclass(frozen=True)
class DeepSeekSettings:
    api_key: str = ""  # 仅在进程内以明文存在；不进入 to_storage_dict，对外一律掩码
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL


@dataclass(frozen=True)
class ChunkingSettings:
    parent_max: int = DEFAULT_PARENT_MAX
    child_max: int = DEFAULT_CHILD_MAX
    overlap: int = DEFAULT_OVERLAP


@dataclass(frozen=True)
class RetrievalSettings:
    top_n: int = DEFAULT_TOP_N
    top_k: int = DEFAULT_TOP_K
    rerank_threshold: float | None = None  # None 表示未配置，不做阈值过滤
    context_char_budget: int = DEFAULT_CONTEXT_CHAR_BUDGET


@dataclass(frozen=True)
class SiteBuildSettings:
    path_prefix: str
    path_keywords: tuple[str, ...]
    max_depth: int
    max_pages: int


def default_site_settings(spec: SiteSpec) -> SiteBuildSettings:
    return SiteBuildSettings(
        path_prefix=spec.default_path_prefix,
        path_keywords=spec.default_path_keywords,
        max_depth=DEFAULT_MAX_DEPTH,
        max_pages=spec.default_max_pages,
    )


def _default_sites() -> dict[str, SiteBuildSettings]:
    return {s.key: default_site_settings(s) for s in INITIAL_SITES}


@dataclass(frozen=True)
class InitialBuildSettings:
    """按站点主机名索引的构建配置。字典请勿原地修改，需要变更时通过 apply_update 生成新值。"""

    sites: dict[str, SiteBuildSettings] = field(default_factory=_default_sites)


@dataclass(frozen=True)
class CleaningSettings:
    similarity_threshold: float = DEFAULT_SIMILARITY  # 与需求 15.4 为同一配置项
    noise_phrases: tuple[str, ...] = DEFAULT_NOISE_PHRASES
    tracking_params: tuple[str, ...] = DEFAULT_TRACKING_PARAMS


@dataclass(frozen=True)
class ScheduleSettings:
    time: str = DEFAULT_SCHEDULE_TIME


@dataclass(frozen=True)
class UiSettings:
    debug_display: bool = False


@dataclass(frozen=True)
class Settings:
    deepseek: DeepSeekSettings = field(default_factory=DeepSeekSettings)
    chunking: ChunkingSettings = field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    initial_build: InitialBuildSettings = field(default_factory=InitialBuildSettings)
    cleaning: CleaningSettings = field(default_factory=CleaningSettings)
    schedule: ScheduleSettings = field(default_factory=ScheduleSettings)
    ui: UiSettings = field(default_factory=UiSettings)

    # ---- 序列化 ----

    def to_storage_dict(self) -> dict[str, Any]:
        """可直接写入 ``settings`` 表（JSON 安全）；**不含** API Key。"""
        return {
            "deepseek": {"base_url": self.deepseek.base_url, "model": self.deepseek.model},
            "chunking": {
                "parent_max": self.chunking.parent_max,
                "child_max": self.chunking.child_max,
                "overlap": self.chunking.overlap,
            },
            "retrieval": {
                "top_n": self.retrieval.top_n,
                "top_k": self.retrieval.top_k,
                "rerank_threshold": self.retrieval.rerank_threshold,
                "context_char_budget": self.retrieval.context_char_budget,
            },
            "initial_build": {
                "sites": {
                    host: {
                        "path_prefix": s.path_prefix,
                        "path_keywords": list(s.path_keywords),
                        "max_depth": s.max_depth,
                        "max_pages": s.max_pages,
                    }
                    for host, s in self.initial_build.sites.items()
                }
            },
            "cleaning": {
                "similarity_threshold": self.cleaning.similarity_threshold,
                "noise_phrases": list(self.cleaning.noise_phrases),
                "tracking_params": list(self.cleaning.tracking_params),
            },
            "schedule": {"time": self.schedule.time},
            "ui": {"debug_display": self.ui.debug_display},
        }

    def to_public_dict(self) -> dict[str, Any]:
        """接口响应用：API Key 以掩码显示（需求 2.5、2.12），未配置时为空串。"""
        data = self.to_storage_dict()
        key = self.deepseek.api_key
        data["deepseek"]["api_key"] = mask_api_key(key) if key else ""
        data["deepseek"]["api_key_configured"] = bool(key)
        return data

    @classmethod
    def from_storage_dict(cls, data: Mapping[str, Any] | None, api_key: str = "") -> Settings:
        """从存储字典重建设置（宽松：缺失字段取默认值，不做校验，存储内容已在保存时校验过）。"""
        data = data or {}
        d = _as_map(data.get("deepseek"))
        c = _as_map(data.get("chunking"))
        r = _as_map(data.get("retrieval"))
        cl = _as_map(data.get("cleaning"))
        sc = _as_map(data.get("schedule"))
        ui = _as_map(data.get("ui"))
        stored_sites = _as_map(_as_map(data.get("initial_build")).get("sites"))

        sites: dict[str, SiteBuildSettings] = {}
        for spec in INITIAL_SITES:
            base = default_site_settings(spec)
            s = _as_map(stored_sites.get(spec.key))
            sites[spec.key] = SiteBuildSettings(
                path_prefix=s.get("path_prefix", base.path_prefix),
                path_keywords=tuple(s.get("path_keywords", base.path_keywords)),
                max_depth=s.get("max_depth", base.max_depth),
                max_pages=s.get("max_pages", base.max_pages),
            )
        return cls(
            deepseek=DeepSeekSettings(
                api_key=api_key,
                base_url=d.get("base_url", DEFAULT_BASE_URL),
                model=d.get("model", DEFAULT_MODEL),
            ),
            chunking=ChunkingSettings(
                parent_max=c.get("parent_max", DEFAULT_PARENT_MAX),
                child_max=c.get("child_max", DEFAULT_CHILD_MAX),
                overlap=c.get("overlap", DEFAULT_OVERLAP),
            ),
            retrieval=RetrievalSettings(
                top_n=r.get("top_n", DEFAULT_TOP_N),
                top_k=r.get("top_k", DEFAULT_TOP_K),
                rerank_threshold=r.get("rerank_threshold"),
                context_char_budget=r.get("context_char_budget", DEFAULT_CONTEXT_CHAR_BUDGET),
            ),
            initial_build=InitialBuildSettings(sites=sites),
            cleaning=CleaningSettings(
                similarity_threshold=cl.get("similarity_threshold", DEFAULT_SIMILARITY),
                noise_phrases=tuple(cl.get("noise_phrases", DEFAULT_NOISE_PHRASES)),
                tracking_params=tuple(cl.get("tracking_params", DEFAULT_TRACKING_PARAMS)),
            ),
            schedule=ScheduleSettings(time=sc.get("time", DEFAULT_SCHEDULE_TIME)),
            ui=UiSettings(debug_display=ui.get("debug_display", False)),
        )


def _as_map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


# --------------------------------------------------------------------------- 基础校验器

class _Errors:
    def __init__(self) -> None:
        self.items: list[FieldError] = []

    def add(self, path: str, code: str, message: str) -> None:
        self.items.append(FieldError(path, code, message))


def _check_str(value: Any, path: str, errs: _Errors, *, lo: int, hi: int, label: str) -> str | None:
    if not isinstance(value, str):
        errs.add(path, "invalid_type", f"{label}必须为字符串")
        return None
    s = value.strip()
    if len(s) < lo:
        if lo == 1:
            errs.add(path, "required", f"{label}不能为空")
        else:
            errs.add(path, "out_of_range", f"{label}长度需为 {lo} 至 {hi} 个字符")
        return None
    if len(s) > hi:
        errs.add(path, "too_long", f"{label}长度不能超过 {hi} 个字符（当前 {len(s)}）")
        return None
    return s


def _check_int(value: Any, path: str, errs: _Errors, *, lo: int, hi: int, label: str) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        errs.add(path, "invalid_type", f"{label}必须为整数")
        return None
    if not lo <= value <= hi:
        errs.add(path, "out_of_range", f"{label}取值范围为 {lo} 至 {hi}")
        return None
    return value


def _check_str_list(
    value: Any, path: str, errs: _Errors, *, max_items: int, lo: int, hi: int, label: str
) -> tuple[str, ...] | None:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        errs.add(path, "invalid_type", f"{label}必须为字符串列表")
        return None
    ok = True
    if len(value) > max_items:
        errs.add(path, "too_many", f"{label}最多 {max_items} 条（当前 {len(value)} 条）")
        ok = False
    out: list[str] = []
    for i, item in enumerate(value):
        s = _check_str(item, f"{path}[{i}]", errs, lo=lo, hi=hi, label=f"{label}第 {i + 1} 条")
        if s is None:
            ok = False
        else:
            out.append(s)
    return tuple(out) if ok else None


def _check_bool(value: Any, path: str, errs: _Errors, *, label: str) -> bool | None:
    if not isinstance(value, bool):
        errs.add(path, "invalid_type", f"{label}必须为布尔值")
        return None
    return value


def _to_decimal(value: Any) -> Decimal | None:
    """数值（int / float / Decimal，非 bool）转 Decimal；float 取最短往返表示，避免 0.9 变成 0.90000…"""
    if isinstance(value, bool):
        return None
    try:
        if isinstance(value, int):
            return Decimal(value)
        if isinstance(value, float):
            if not math.isfinite(value):
                return None
            return Decimal(repr(value))
        if isinstance(value, Decimal):
            return value if value.is_finite() else None
    except InvalidOperation:
        return None
    return None


def _check_similarity(value: Any, path: str, errs: _Errors) -> float | None:
    label = "相似度阈值"
    d = _to_decimal(value)
    if d is None:
        errs.add(path, "invalid_type", f"{label}必须为数值")
        return None
    lo, hi = SIMILARITY_RANGE
    if not lo <= d <= hi:
        errs.add(path, "out_of_range", f"{label}取值范围为 0.50 至 1.00")
        return None
    if d.normalize().as_tuple().exponent < -2:  # type: ignore[operator]
        errs.add(path, "invalid_format", f"{label}最多保留两位小数")
        return None
    return float(d.quantize(Decimal("0.01")))


def _check_rerank_threshold(value: Any, path: str, errs: _Errors) -> tuple[bool, float | None]:
    """返回 (是否通过, 值)。None 表示"未配置"，合法。"""
    label = "rerank 最低分阈值"
    if value is None:
        return True, None
    d = _to_decimal(value)
    if d is None:
        errs.add(path, "invalid_type", f"{label}必须为数值或留空")
        return False, None
    lo, hi = RERANK_THRESHOLD_RANGE
    if not lo <= float(d) <= hi:
        errs.add(path, "out_of_range", f"{label}取值范围为 {lo:.2f} 至 {hi:.2f}")
        return False, None
    return True, float(value)


def _check_base_url(value: Any, path: str, errs: _Errors) -> str | None:
    s = _check_str(value, path, errs, lo=1, hi=BASE_URL_MAX, label="API Base URL")
    if s is None:
        return None
    try:
        parts = urlsplit(s)
        _ = parts.port  # 端口非法时抛 ValueError
        host = parts.hostname
    except ValueError:
        errs.add(path, "invalid_format", "API Base URL 不是合法的 URL")
        return None
    if (
        parts.scheme.lower() not in ("http", "https")
        or not host
        or any(ch.isspace() or ord(ch) < 0x20 for ch in s)
    ):
        errs.add(path, "invalid_format", "API Base URL 必须是以 http:// 或 https:// 开头的合法 URL")
        return None
    return s


def _check_unknown(req: Mapping[str, Any], allowed: Sequence[str], prefix: str, errs: _Errors) -> None:
    for key in req:
        if key not in allowed:
            errs.add(f"{prefix}{key}", "unknown_field", f"未知配置项：{prefix}{key}")


def _section(request: Mapping[str, Any], name: str, errs: _Errors) -> Mapping[str, Any]:
    if name not in request:
        return {}
    sec = request[name]
    if not isinstance(sec, Mapping):
        errs.add(name, "invalid_type", f"{name} 必须为对象")
        return {}
    return sec


# --------------------------------------------------------------------------- 各分区

def _parse_deepseek(req: Mapping[str, Any], cur: DeepSeekSettings, errs: _Errors) -> DeepSeekSettings:
    _check_unknown(req, ("api_key", "base_url", "model"), "deepseek.", errs)

    submitted = req.get("api_key", cur.api_key)
    if cur.api_key and isinstance(submitted, str) and submitted == mask_api_key(cur.api_key):
        api_key: str | None = cur.api_key  # 需求 2.6：未修改掩码内容则保留原 Key
    else:
        api_key = _check_str(submitted, "deepseek.api_key", errs, lo=1, hi=API_KEY_MAX, label="API Key")
    base_url = _check_base_url(req.get("base_url", cur.base_url), "deepseek.base_url", errs)
    model = _check_str(req.get("model", cur.model), "deepseek.model", errs, lo=1, hi=MODEL_MAX, label="对话模型名称")
    return DeepSeekSettings(api_key or "", base_url or "", model or "")


def _parse_chunking(req: Mapping[str, Any], cur: ChunkingSettings, errs: _Errors) -> ChunkingSettings:
    _check_unknown(req, ("parent_max", "child_max", "overlap"), "chunking.", errs)
    parent = _check_int(req.get("parent_max", cur.parent_max), "chunking.parent_max", errs,
                        lo=PARENT_MAX_RANGE[0], hi=PARENT_MAX_RANGE[1], label="Parent_Chunk 长度上限")
    child = _check_int(req.get("child_max", cur.child_max), "chunking.child_max", errs,
                       lo=CHILD_MAX_RANGE[0], hi=CHILD_MAX_RANGE[1], label="Child_Chunk 长度上限")
    raw_overlap = req.get("overlap", cur.overlap)
    # 重叠上限依赖 child_max；child_max 本身非法时只检查下限与类型
    overlap_hi = child // 2 if child is not None else CHILD_MAX_RANGE[1] // 2
    overlap = _check_int(raw_overlap, "chunking.overlap", errs, lo=0, hi=overlap_hi,
                         label="相邻 Child_Chunk 重叠长度（不超过 Child 上限的 50%）")
    if parent is not None and child is not None and child >= parent:
        errs.add("chunking.child_max", "relation", "Child_Chunk 长度上限必须小于 Parent_Chunk 长度上限")
    return ChunkingSettings(parent or 0, child or 0, overlap if overlap is not None else 0)


def _parse_retrieval(req: Mapping[str, Any], cur: RetrievalSettings, errs: _Errors) -> RetrievalSettings:
    _check_unknown(req, ("top_n", "top_k", "rerank_threshold", "context_char_budget"), "retrieval.", errs)
    n = _check_int(req.get("top_n", cur.top_n), "retrieval.top_n", errs,
                   lo=TOP_N_RANGE[0], hi=TOP_N_RANGE[1], label="检索候选数 N")
    k = _check_int(req.get("top_k", cur.top_k), "retrieval.top_k", errs,
                   lo=TOP_K_RANGE[0], hi=TOP_K_RANGE[1], label="保留数量 K")
    _, threshold = _check_rerank_threshold(
        req.get("rerank_threshold", cur.rerank_threshold), "retrieval.rerank_threshold", errs)
    budget = _check_int(req.get("context_char_budget", cur.context_char_budget),
                        "retrieval.context_char_budget", errs,
                        lo=CONTEXT_CHAR_BUDGET_RANGE[0], hi=CONTEXT_CHAR_BUDGET_RANGE[1],
                        label="上下文字符预算")
    return RetrievalSettings(n or 0, k or 0, threshold, budget or 0)


def _parse_site(
    host: str, req: Mapping[str, Any], cur: SiteBuildSettings, errs: _Errors
) -> SiteBuildSettings:
    spec = SITE_SPECS[host]
    prefix = f"initial_build.sites[{host}]."
    _check_unknown(req, ("path_prefix", "path_keywords", "max_depth", "max_pages"), prefix, errs)

    path_prefix = _check_str(req.get("path_prefix", cur.path_prefix), prefix + "path_prefix", errs,
                             lo=1, hi=PATH_PREFIX_MAX, label="路径前缀")
    if path_prefix is not None and not path_prefix.startswith("/"):
        errs.add(prefix + "path_prefix", "invalid_format", "路径前缀必须以 / 开头")
        path_prefix = None
    keywords = _check_str_list(req.get("path_keywords", cur.path_keywords), prefix + "path_keywords", errs,
                               max_items=KEYWORDS_MAX_ITEMS, lo=1, hi=KEYWORD_MAX_LEN, label="路径关键字")
    depth = _check_int(req.get("max_depth", cur.max_depth), prefix + "max_depth", errs,
                       lo=MAX_DEPTH_RANGE[0], hi=MAX_DEPTH_RANGE[1], label="最大链接深度")
    pages = _check_int(req.get("max_pages", cur.max_pages), prefix + "max_pages", errs,
                       lo=1, hi=spec.max_pages_cap, label="最大抓取页面数")
    return SiteBuildSettings(path_prefix or "", keywords or (), depth if depth is not None else 0, pages or 0)


def _parse_initial_build(
    req: Mapping[str, Any], cur: InitialBuildSettings, errs: _Errors
) -> InitialBuildSettings:
    _check_unknown(req, ("sites",), "initial_build.", errs)
    req_sites: Mapping[str, Any] = {}
    if "sites" in req:
        if isinstance(req["sites"], Mapping):
            req_sites = req["sites"]
        else:
            errs.add("initial_build.sites", "invalid_type", "sites 必须为对象")
    for host in req_sites:
        if host not in SITE_SPECS:
            errs.add(f"initial_build.sites[{host}]", "unknown_field", f"未知入口站点：{host}")

    sites: dict[str, SiteBuildSettings] = {}
    for spec in INITIAL_SITES:
        cur_site = cur.sites.get(spec.key) or default_site_settings(spec)
        raw = req_sites.get(spec.key, {})
        if not isinstance(raw, Mapping):
            errs.add(f"initial_build.sites[{spec.key}]", "invalid_type", "站点配置必须为对象")
            raw = {}
        sites[spec.key] = _parse_site(spec.key, raw, cur_site, errs)
    return InitialBuildSettings(sites=sites)


def _parse_cleaning(req: Mapping[str, Any], cur: CleaningSettings, errs: _Errors) -> CleaningSettings:
    _check_unknown(req, ("similarity_threshold", "noise_phrases", "tracking_params"), "cleaning.", errs)
    sim = _check_similarity(req.get("similarity_threshold", cur.similarity_threshold),
                            "cleaning.similarity_threshold", errs)
    noise = _check_str_list(req.get("noise_phrases", cur.noise_phrases), "cleaning.noise_phrases", errs,
                            max_items=NOISE_MAX_ITEMS, lo=1, hi=NOISE_MAX_LEN, label="噪声短语")
    tracking = _check_str_list(req.get("tracking_params", cur.tracking_params), "cleaning.tracking_params",
                               errs, max_items=TRACKING_MAX_ITEMS, lo=1, hi=TRACKING_MAX_LEN,
                               label="跟踪参数")
    return CleaningSettings(sim if sim is not None else 0.0, noise or (), tracking or ())


def _parse_schedule(req: Mapping[str, Any], cur: ScheduleSettings, errs: _Errors) -> ScheduleSettings:
    _check_unknown(req, ("time",), "schedule.", errs)
    value = req.get("time", cur.time)
    if not isinstance(value, str):
        errs.add("schedule.time", "invalid_type", "调度时间必须为字符串")
        return ScheduleSettings("")
    if not _TIME_RE.fullmatch(value) or int(value[:2]) > 23 or int(value[3:]) > 59:
        errs.add("schedule.time", "invalid_format", "调度时间格式为 HH:MM，取值范围 00:00 至 23:59")
        return ScheduleSettings("")
    return ScheduleSettings(value)


def _parse_ui(req: Mapping[str, Any], cur: UiSettings, errs: _Errors) -> UiSettings:
    _check_unknown(req, ("debug_display",), "ui.", errs)
    v = _check_bool(req.get("debug_display", cur.debug_display), "ui.debug_display", errs, label="调试显示开关")
    return UiSettings(bool(v))


# --------------------------------------------------------------------------- 入口

_SECTIONS = ("deepseek", "chunking", "retrieval", "initial_build", "cleaning", "schedule", "ui")


def apply_update(current: Settings, request: Mapping[str, Any]) -> tuple[Settings, list[FieldError]]:
    """把 ``request`` 叠加到 ``current`` 上并做全量校验。

    - 全部合法：返回 ``(新设置, [])``。
    - 有任何违规：返回 ``(current, errors)``，``errors`` 含**全部**违规字段，已存配置不变。
    """
    errs = _Errors()
    if not isinstance(request, Mapping):
        errs.add("", "invalid_type", "请求必须为对象")
        return current, errs.items
    _check_unknown(request, _SECTIONS, "", errs)

    new = Settings(
        deepseek=_parse_deepseek(_section(request, "deepseek", errs), current.deepseek, errs),
        chunking=_parse_chunking(_section(request, "chunking", errs), current.chunking, errs),
        retrieval=_parse_retrieval(_section(request, "retrieval", errs), current.retrieval, errs),
        initial_build=_parse_initial_build(
            _section(request, "initial_build", errs), current.initial_build, errs),
        cleaning=_parse_cleaning(_section(request, "cleaning", errs), current.cleaning, errs),
        schedule=_parse_schedule(_section(request, "schedule", errs), current.schedule, errs),
        ui=_parse_ui(_section(request, "ui", errs), current.ui, errs),
    )
    if errs.items:
        return current, errs.items
    return new, []
