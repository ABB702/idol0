"""更新图的节点库（任务 12.23）：首次构建与每日更新共用。

设计要点
========

- **一篇文章一条流水线**：状态 :class:`ArticleCtx` 在节点间传递。任一节点判定该文章被丢弃 / 跳过 / 入库完成时，
  把 :class:`Outcome` 写入 ``ctx["outcome"]``；图的条件边（:func:`route`）据此跳到 ``record_outcome``，
  由它**一次性**经丢弃台账记录并写一条执行轨迹步骤（含各节点耗时），然后继续下一篇。
- **依赖注入**：所有外部依赖（抓取适配器、LLM、Embedding_Client、设置存储、数据库、台账、判重器、配额闸门）
  都在 :class:`UpdateEnv` 里，节点本身无全局状态，测试可全部替换。
- **每篇文章取一次设置快照**（``check_url`` 节点开头）：切分 / 清洗等配置只对保存之后开始处理的文章生效
  （需求 7.6、22.16）。
- **数据库访问**：台账与判重器只需要 ``execute``，这里用 :class:`PoolExecutor` 把每条语句放到独立的池连接上
  自动提交，避免长时间持有事务；入库使用单独的池连接与事务（``kb_repo`` 的单事务入库）。
- **嵌入模型未就绪**：``embed`` 节点发布 ``embedding_paused`` 事件并阻塞，直到嵌入模型恢复就绪
  （订阅就绪信号，另有 5 秒轮询兜底，恢复后 60 秒内继续，需求 21.14），期间不丢弃文章、不入库。

节点顺序（每日更新）::

    check_url → fetch → parse → clean → dedup_content → filter_classify → check_pages → chunk
              → check_chunks → embed → ingest → record_outcome

首次构建没有白名单 / 过滤 / 配额：由 :func:`build_article_graph` 之外的调用方（Initial_Builder）按需组合同一批节点，
并通过 ``env.initial_topic`` 给出主题。节点不关心图的形状，只读写 ``ctx``。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import Any, Literal, Protocol, TypedDict

import psycopg
from dateutil import parser as date_parser
from psycopg_pool import PoolTimeout

from app.content.chunker import chunk_document
from app.content.cleaner import CleaningError, clean_for_ingest
from app.content.dedup import DedupError, DedupKind, Deduplicator, fingerprint
from app.content.document import Document
from app.content.parser import ParseError, parse_html
from app.content.printer import print_markdown
from app.content.url_norm import normalize_url
from app.crawl.adapters.base import CrawlMode, FetchError, RawPage, SourceAdapter
from app.crawl.whitelist import COMMUNITY, match_whitelist
from app.db import kb_repo
from app.db.errors import DuplicateSourceUrl, IngestError
from app.db.kb_repo import INITIAL_BATCH, NewDocument
from app.events import EventBus
from app.models.errors import ModelNotReady
from app.settings.schema import Settings
from app.trace import TraceRecorder, describe_error
from app.update.discard import DiscardLedger, FailureStep
from app.update.filter_classify import FilterLLM, SourceKind, filter_and_classify
from app.update.quota import QuotaGate

logger = logging.getLogger(__name__)

__all__ = [
    "EVENT_EMBEDDING_PAUSED",
    "ArticleCtx",
    "ArticleNodes",
    "EmbeddingGate",
    "Outcome",
    "PoolExecutor",
    "UpdateEnv",
    "route",
]

EVENT_EMBEDDING_PAUSED = "embedding_paused"
EMBEDDING_POLL_SECONDS = 5.0

# 丢弃类别（与 discard_records.category 的 CHECK 约束一致）
CAT_NOT_WHITELISTED = "非白名单"
CAT_NOT_TOPIC = "非主题"
CAT_DUPLICATE = "重复"
CAT_OVER_QUOTA = "超出配额"
CAT_FETCH_FAILED = "抓取失败"

OutcomeKind = Literal["ingested", "discarded", "skipped"]


# --------------------------------------------------------------------------- 数据结构


@dataclass(frozen=True, slots=True)
class Outcome:
    """一篇文章处理的终态。

    - ``ingested``：已入库；
    - ``discarded``：计入丢弃统计（``category`` 为 12 类之一，或由 ``step`` 映射）；
    - ``skipped``：同一任务内重复 URL，不计入任何类别。
    """

    kind: OutcomeKind
    category: str | None = None
    step: FailureStep | None = None
    reason: str = ""
    topic: str | None = None
    fetch_error: FetchError | None = None
    document_id: str | None = None
    child_count: int = 0


class ArticleCtx(TypedDict, total=False):
    url: str
    site: str  # 适配器 site_key
    depth: int
    candidate: Any  # app.crawl.adapters.base.Candidate | None
    account_token: str | None
    settings: Settings
    normalized_url: str
    raw: RawPage
    document: Document
    markdown: str
    content_hash: str
    simhash: int
    topic: str
    chunks: Any  # ChunkPlan
    embeddings: list[list[float]]
    outcome: Outcome
    timings: list[tuple[str, int]]


class EmbeddingSignal(Protocol):
    def is_ready(self) -> bool: ...
    def subscribe(self, listener: Callable[[bool], None]) -> Callable[[], None]: ...


class _Executor(Protocol):
    async def execute(self, query: Any, params: Any = None) -> Any: ...


class PoolExecutor:
    """只提供 ``execute`` 的连接外观：每条语句借一条池连接，自动提交后归还。

    返回的游标结果已缓冲在客户端，归还连接后仍可 ``fetchone`` / ``fetchall``。
    供 :class:`DiscardLedger` 与 :class:`Deduplicator` 在长时间运行的任务中使用。
    """

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    async def execute(self, query: Any, params: Any = None) -> Any:
        async with self._pool.connection() as conn:
            return await conn.execute(query, params)


class EmbeddingGate:
    """等待嵌入模型就绪（需求 21.14）。"""

    def __init__(self, signal: EmbeddingSignal | None, bus: EventBus | None, poll: float = EMBEDDING_POLL_SECONDS):
        self._signal = signal
        self._bus = bus
        self._poll = poll

    def is_ready(self) -> bool:
        return self._signal is None or self._signal.is_ready()

    async def wait_ready(self, run_id: str) -> None:
        if self.is_ready():
            return
        self._publish(run_id, True)
        woke = asyncio.Event()
        unsubscribe = self._signal.subscribe(lambda ready: woke.set() if ready else None)  # type: ignore[union-attr]
        try:
            while not self.is_ready():
                try:
                    await asyncio.wait_for(woke.wait(), self._poll)
                except TimeoutError:
                    pass
                woke.clear()
        finally:
            unsubscribe()
            self._publish(run_id, False)

    def _publish(self, run_id: str, paused: bool) -> None:
        if self._bus is not None:
            self._bus.publish(EVENT_EMBEDDING_PAUSED, {"run_id": run_id, "paused": paused})


class Embedder(Protocol):
    def encode(self, texts: Any) -> list[list[float]]: ...


@dataclass(slots=True)
class UpdateEnv:
    """一次运行（首次构建或每日更新）的依赖与共享状态。"""

    pool: Any
    mode: CrawlMode
    run_id: str
    run_date: date
    settings_provider: Callable[[], Awaitable[Settings]]
    adapter_for: Callable[[str], SourceAdapter]
    llm: FilterLLM | None
    embedding: Embedder
    embedding_gate: EmbeddingGate
    ledger: DiscardLedger
    dedup: Deduplicator
    recorder: TraceRecorder
    gate: QuotaGate | None = None  # 每日更新才有
    initial_topic: Callable[[str], tuple[str, str | None]] | None = None  # site -> (主题, build_site)；首次构建
    clock: Callable[[], datetime] = datetime.now
    on_progress: Callable[[dict[str, int]], Awaitable[None]] | None = None
    # failed：抓取 / 解析 / 过滤 / 入库失败的文章数（决定"部分成功"）；db_errors：因数据库不可访问导致的失败数
    stats: dict[str, int] = field(
        default_factory=lambda: {"ingested": 0, "discarded": 0, "skipped": 0, "chunks": 0, "failed": 0, "db_errors": 0}
    )

    @property
    def daily(self) -> bool:
        return self.mode is CrawlMode.DAILY_UPDATE

    @property
    def ingest_batch(self) -> str:
        return self.run_date.isoformat() if self.daily else INITIAL_BATCH


def route(ctx: ArticleCtx) -> str:
    """条件边：出现终态则去 ``record_outcome``，否则 ``next``。"""
    return "record_outcome" if ctx.get("outcome") is not None else "next"


def _is_db_down(exc: BaseException | None) -> bool:
    """异常链中是否包含数据库连接类错误（数据库不可访问）。"""
    while exc is not None:
        if isinstance(exc, (psycopg.OperationalError, PoolTimeout)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _published_at(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return date_parser.isoparse(value)
    except (ValueError, OverflowError):
        try:
            return date_parser.parse(value)
        except (ValueError, OverflowError):
            return None


# --------------------------------------------------------------------------- 节点


class ArticleNodes:
    """节点集合。每个节点是 ``async (ctx) -> dict``，返回对 ``ctx`` 的增量更新。"""

    def __init__(self, env: UpdateEnv) -> None:
        self.env = env

    # -- 工具 -------------------------------------------------------------- #

    @staticmethod
    def _timed(ctx: ArticleCtx, name: str, started: float) -> list[tuple[str, int]]:
        return [*ctx.get("timings", []), (name, int((time.perf_counter() - started) * 1000))]

    @staticmethod
    def _stop(update: dict[str, Any], ctx: ArticleCtx, name: str, started: float, outcome: Outcome) -> dict[str, Any]:
        update["outcome"] = outcome
        update["timings"] = ArticleNodes._timed(ctx, name, started)
        return update

    def _discard(
        self, ctx: ArticleCtx, name: str, started: float, *, category: str | None = None,
        step: FailureStep | None = None, reason: str, topic: str | None = None, extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._stop(
            dict(extra or {}), ctx, name, started,
            Outcome("discarded", category=category, step=step, reason=reason, topic=topic),
        )

    def _ok(self, ctx: ArticleCtx, name: str, started: float, update: dict[str, Any]) -> dict[str, Any]:
        update["timings"] = self._timed(ctx, name, started)
        return update

    def _count_db_error(self, exc: BaseException) -> None:
        if _is_db_down(exc):
            self.env.stats["db_errors"] += 1

    # -- 1. URL 规范化 + 白名单 + URL 判重 ---------------------------------- #

    async def check_url(self, ctx: ArticleCtx) -> dict[str, Any]:
        started = time.perf_counter()
        env = self.env
        settings = await env.settings_provider()  # 本篇文章的设置快照
        update: dict[str, Any] = {"settings": settings, "timings": []}
        url = ctx["url"]

        norm = normalize_url(url, settings.cleaning.tracking_params)
        if not norm.valid or norm.url is None:
            return self._discard(
                ctx, "check_url", started, category=CAT_FETCH_FAILED, reason="URL 不合法", extra=update
            )
        normalized = norm.url
        update["normalized_url"] = normalized

        if env.daily and match_whitelist(normalized, ctx.get("account_token")) is None:
            return self._discard(ctx, "check_url", started, category=CAT_NOT_WHITELISTED, reason="不在每日白名单内", extra=update)

        try:
            result = await env.dedup.check_url(normalized)
        except DedupError as exc:
            self._count_db_error(exc)
            return self._discard(ctx, "check_url", started, step=FailureStep.CLEAN, reason=str(exc), extra=update)
        if result.kind is DedupKind.IN_TASK:
            return self._stop(update, ctx, "check_url", started, Outcome("skipped", reason=result.reason))
        if result.is_duplicate:
            return self._discard(ctx, "check_url", started, category=CAT_DUPLICATE, reason=result.reason, extra=update)
        return self._ok(ctx, "check_url", started, update)

    # -- 2. 抓取 ------------------------------------------------------------ #

    async def fetch(self, ctx: ArticleCtx) -> dict[str, Any]:
        started = time.perf_counter()
        adapter = self.env.adapter_for(ctx["site"])
        try:
            raw = await adapter.fetch(ctx["url"])
        except FetchError as err:
            return self._stop(
                {}, ctx, "fetch", started,
                Outcome("discarded", step=FailureStep.FETCH, reason=err.reason, fetch_error=err),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 适配器内部异常同样按抓取失败处理
            return self._discard(ctx, "fetch", started, step=FailureStep.FETCH, reason=describe_error(exc))
        return self._ok(ctx, "fetch", started, {"raw": raw})

    # -- 3. 解析 ------------------------------------------------------------ #

    async def parse(self, ctx: ArticleCtx) -> dict[str, Any]:
        started = time.perf_counter()
        adapter = self.env.adapter_for(ctx["site"])
        raw = ctx["raw"]
        try:
            doc = await asyncio.to_thread(
                parse_html,
                raw.content,
                raw.headers,
                raw.final_url,
                main_node_selectors=adapter.main_node_selectors(),
                author_selectors=adapter.author_selectors(),
            )
        except ParseError as err:
            return self._discard(ctx, "parse", started, step=FailureStep.PARSE, reason=f"{err.category.value}：{err.detail}".strip("："))
        except Exception as exc:  # noqa: BLE001
            return self._discard(ctx, "parse", started, step=FailureStep.PARSE, reason=describe_error(exc))
        candidate = ctx.get("candidate")
        meta = replace(
            doc.meta,
            title=doc.meta.title or (candidate.title if candidate else None),
            author=doc.meta.author or (candidate.author if candidate else None),
            published_at=doc.meta.published_at or (candidate.published_at if candidate else None),
            source_url=ctx.get("normalized_url", ctx["url"]),
            source_site=ctx["site"],
        )
        return self._ok(ctx, "parse", started, {"document": Document(doc.blocks, meta)})

    # -- 4. 清洗 + 内容判重 -------------------------------------------------- #

    async def clean(self, ctx: ArticleCtx) -> dict[str, Any]:
        started = time.perf_counter()
        settings = ctx["settings"]
        try:
            doc = await asyncio.to_thread(clean_for_ingest, ctx["document"], settings.cleaning)
            markdown = print_markdown(doc)
            fp = fingerprint(markdown)
        except (CleaningError, ParseError) as exc:
            return self._discard(ctx, "clean", started, step=FailureStep.CLEAN, reason=str(exc))
        except Exception as exc:  # noqa: BLE001 - 哈希 / 相似度计算失败同样计入解析失败（需求 22.15）
            return self._discard(ctx, "clean", started, step=FailureStep.CLEAN, reason=describe_error(exc))
        update: dict[str, Any] = {
            "document": doc, "markdown": markdown, "content_hash": fp.content_hash, "simhash": fp.simhash,
        }
        try:
            result = await self.env.dedup.check_content(
                ctx["normalized_url"], markdown, threshold=settings.cleaning.similarity_threshold, fp=fp
            )
        except DedupError as exc:
            return self._discard(ctx, "clean", started, step=FailureStep.CLEAN, reason=str(exc), extra=update)
        if result.is_duplicate:
            return self._discard(ctx, "clean", started, category=CAT_DUPLICATE, reason=result.reason, extra=update)
        return self._ok(ctx, "clean", started, update)

    # -- 5. 过滤 + 主题分类（每日更新）/ 固定主题（首次构建）-------------------- #

    async def filter_classify(self, ctx: ArticleCtx) -> dict[str, Any]:
        started = time.perf_counter()
        env = self.env
        if not env.daily:
            if env.initial_topic is None:
                return self._discard(ctx, "filter_classify", started, step=FailureStep.CLASSIFY, reason="未配置首次构建主题")
            topic, _ = env.initial_topic(ctx["site"])
            return self._ok(ctx, "filter_classify", started, {"topic": topic})

        assert env.llm is not None, "每日更新需要 LLM"
        adapter = env.adapter_for(ctx["site"])
        candidate = ctx.get("candidate")
        match = match_whitelist(ctx["normalized_url"], ctx.get("account_token"))
        kind = SourceKind.COMMUNITY if match is not None and match.category == COMMUNITY else SourceKind.TECH_TEAM
        meta: dict[str, Any] = dict(candidate.extra.get("author_meta") or {}) if candidate else {}
        extractor = getattr(adapter, "extract_author_meta", None)
        if extractor is not None and ctx.get("raw") is not None:
            try:
                meta.update(extractor(ctx["raw"]))
            except Exception:  # noqa: BLE001 - 认证标识提取失败按非官方处理
                pass
        doc = ctx["document"]
        result = await filter_and_classify(
            env.llm,
            source_kind=kind,
            site=ctx["site"],
            title=doc.meta.title or "",
            body=ctx["markdown"][:3000],
            author=doc.meta.author,
            account_info=meta or None,
            adapter_official=adapter.author_is_official(meta) if meta else None,
        )
        if result.failed:
            return self._discard(ctx, "filter_classify", started, category=result.discard_category, reason=result.reason)
        if not result.keep:
            return self._discard(ctx, "filter_classify", started, category=result.discard_category, reason=result.reason, topic=result.topic)
        if result.topic is None or result.topic == CAT_NOT_TOPIC:
            return self._discard(ctx, "filter_classify", started, category=CAT_NOT_TOPIC, reason=result.reason)
        return self._ok(ctx, "filter_classify", started, {"topic": result.topic})

    # -- 6. 页面配额（每日更新）---------------------------------------------- #

    async def check_pages(self, ctx: ArticleCtx) -> dict[str, Any]:
        started = time.perf_counter()
        gate = self.env.gate
        if gate is not None and not gate.check_pages(ctx["topic"]):
            return self._discard(ctx, "check_pages", started, category=CAT_OVER_QUOTA, reason="页面配额已满", topic=ctx["topic"])
        return self._ok(ctx, "check_pages", started, {})

    # -- 7. 切分 ------------------------------------------------------------- #

    async def chunk(self, ctx: ArticleCtx) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            plan = await asyncio.to_thread(chunk_document, ctx["markdown"], ctx["settings"].chunking)
        except Exception as exc:  # noqa: BLE001
            return self._discard(ctx, "chunk", started, step=FailureStep.CHUNK, reason=describe_error(exc), topic=ctx.get("topic"))
        return self._ok(ctx, "chunk", started, {"chunks": plan})

    # -- 8. chunk 配额（每日更新）-------------------------------------------- #

    async def check_chunks(self, ctx: ArticleCtx) -> dict[str, Any]:
        started = time.perf_counter()
        gate = self.env.gate
        if gate is not None and not gate.check_chunks(ctx["topic"], ctx["chunks"].child_count()):
            return self._discard(ctx, "check_chunks", started, category=CAT_OVER_QUOTA, reason="chunk 配额不足", topic=ctx["topic"])
        return self._ok(ctx, "check_chunks", started, {})

    # -- 9. 向量化 ----------------------------------------------------------- #

    async def embed(self, ctx: ArticleCtx) -> dict[str, Any]:
        started = time.perf_counter()
        env = self.env
        texts = [c.content for p in sorted(ctx["chunks"].parents, key=lambda p: p.seq) for c in p.children]
        while True:
            await env.embedding_gate.wait_ready(env.run_id)  # 未就绪时阻塞并发布 embedding_paused
            try:
                vectors = await asyncio.to_thread(env.embedding.encode, texts)
                break
            except ModelNotReady:
                continue  # 竞态：检查后模型被卸载，回到等待
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                return self._discard(ctx, "embed", started, step=FailureStep.EMBED, reason=describe_error(exc), topic=ctx.get("topic"))
        if len(vectors) != len(texts):
            return self._discard(ctx, "embed", started, step=FailureStep.EMBED, reason="向量数量与 Child_Chunk 数量不一致", topic=ctx.get("topic"))
        return self._ok(ctx, "embed", started, {"embeddings": vectors})

    # -- 10. 入库 ------------------------------------------------------------ #

    async def ingest(self, ctx: ArticleCtx) -> dict[str, Any]:
        started = time.perf_counter()
        env = self.env
        doc = ctx["document"]
        topic = ctx["topic"]
        build_site = env.initial_topic(ctx["site"])[1] if (not env.daily and env.initial_topic) else None
        new_doc = NewDocument(
            source_url=ctx["normalized_url"],
            source_site=ctx["site"],
            topic=topic,
            ingest_batch=env.ingest_batch,
            crawled_at=env.clock().astimezone(),
            content_hash=ctx["content_hash"],
            simhash=ctx["simhash"],
            markdown=ctx["markdown"],
            plan=ctx["chunks"],
            embeddings=ctx["embeddings"],
            title=doc.meta.title,
            author=doc.meta.author,
            published_at=_published_at(doc.meta.published_at),
            build_site=build_site,
            run_id=_uuid(env.run_id),
        )
        try:
            async with env.pool.connection() as conn:
                if env.daily:
                    result = await kb_repo.ingest_document(conn, new_doc)
                else:
                    result = await kb_repo.replace_initial_batch_document(conn, new_doc)
        except DuplicateSourceUrl:
            return self._discard(ctx, "ingest", started, category=CAT_DUPLICATE, reason="来源 URL 已存在", topic=topic)
        except IngestError as exc:
            self._count_db_error(exc)
            return self._discard(ctx, "ingest", started, step=FailureStep.INGEST, reason=str(exc), topic=topic)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 知识库不可访问等
            self._count_db_error(exc)
            return self._discard(ctx, "ingest", started, step=FailureStep.INGEST, reason=describe_error(exc), topic=topic)
        if env.gate is not None:
            env.gate.commit(topic, result.child_count)
        outcome = Outcome(
            "ingested", topic=topic, document_id=str(result.document_id), child_count=result.child_count
        )
        return self._stop({}, ctx, "ingest", started, outcome)

    # -- 11. 记录结果 --------------------------------------------------------- #

    async def record_outcome(self, ctx: ArticleCtx) -> dict[str, Any]:
        """经丢弃台账记录终态并写一条执行轨迹步骤；之后图继续处理下一篇。不抛业务异常。"""
        env = self.env
        outcome = ctx["outcome"]
        url = ctx.get("normalized_url") or ctx["url"]
        status = "success"
        error: str | None = None
        try:
            if outcome.kind == "ingested":
                env.ledger.mark_processed(url)
                env.stats["ingested"] += 1
                env.stats["chunks"] += outcome.child_count
            elif outcome.kind == "skipped":
                env.stats["skipped"] += 1
                status = "skipped"
            else:
                status = "failed" if outcome.step is not None else "skipped"
                error = outcome.reason or None
                if outcome.step is not None or outcome.fetch_error is not None:
                    env.stats["failed"] += 1
                if outcome.fetch_error is not None:
                    await env.ledger.record_fetch_error(url, outcome.fetch_error)
                elif outcome.step is not None:
                    await env.ledger.record_step_failure(url, outcome.step, outcome.reason, topic=outcome.topic)
                else:
                    await env.ledger.record(url, outcome.category or CAT_FETCH_FAILED, outcome.reason, topic=outcome.topic)
                env.stats["discarded"] += 1
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 台账写入失败不能中断整个运行
            logger.error("记录文章结果失败（%s）：%s", url, describe_error(exc))
        try:
            await env.recorder.record(
                "article",
                status,  # type: ignore[arg-type]
                duration_ms=sum(ms for _, ms in ctx.get("timings", [])),
                error=error,
                detail={
                    "url": url,
                    "site": ctx.get("site"),
                    "outcome": outcome.kind,
                    "category": outcome.category,
                    "step": outcome.step.value if outcome.step else None,
                    "topic": outcome.topic,
                    "reason": outcome.reason,
                    "timings": [{"node": n, "ms": ms} for n, ms in ctx.get("timings", [])],
                },
            )
        except Exception:  # noqa: BLE001 - TraceRecorder 自身已吞掉写入异常，这里兜底
            pass
        if env.on_progress is not None:
            try:
                await env.on_progress(dict(env.stats))
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - 进度上报失败不影响运行
                logger.warning("上报更新进度失败", exc_info=True)
        return {}


def _uuid(value: str) -> Any:
    import uuid

    return uuid.UUID(str(value))


# 供 12.24 / 12.25 引用的节点名顺序（每日更新）
DAILY_NODE_ORDER: tuple[str, ...] = (
    "check_url", "fetch", "parse", "clean", "filter_classify", "check_pages", "chunk", "check_chunks", "embed", "ingest",
)
INITIAL_NODE_ORDER: tuple[str, ...] = (
    "check_url", "fetch", "parse", "clean", "filter_classify", "chunk", "embed", "ingest",
)

