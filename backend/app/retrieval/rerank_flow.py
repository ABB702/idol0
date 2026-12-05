"""Rerank 流程：重排序、阈值过滤、取前 K。

对应需求 10.1、10.2、10.3、10.4 与设计 6.5：
- ``rerank_children``：以用户原始问题为查询，对全部融合候选的子块文本打分，按分数
  降序稳定排序（同分保持其在融合候选列表中的相对顺序）；输出集合等于输入集合；
- ``filter_by_threshold``：严格小于阈值才丢弃，等于阈值保留；阈值为 ``None`` 不过滤；
- ``take_top_k``：取前 K 个（K 为 1–20，剩余不足 K 取全部）；
- ``rank_by_fusion``：rerank 降级（失败 / 超时 / 模型未就绪）时的替代排序，
  跳过阈值过滤，直接按融合顺序取前 K，排序依据为融合分数（需求 10.5）。

Reranker 是可注入依赖，这里只依赖 ``Reranker`` 协议。协议是同步的：调用方（检索管线）
负责把它放到线程中执行并施加 15 秒超时。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from app.retrieval.types import FusedCandidate, RankedChild

__all__ = [
    "DEFAULT_TOP_K",
    "MAX_TOP_K",
    "MIN_TOP_K",
    "Reranker",
    "filter_by_threshold",
    "rank_by_fusion",
    "rerank_children",
    "rerank_and_select",
    "take_top_k",
]

MIN_TOP_K = 1
MAX_TOP_K = 20
DEFAULT_TOP_K = 5


class Reranker(Protocol):
    """Reranker 协议：对 ``texts`` 中每段文本相对 ``query`` 打分，返回等长分数列表。"""

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


def _check_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or not MIN_TOP_K <= k <= MAX_TOP_K:
        raise ValueError(f"K 必须是 {MIN_TOP_K}–{MAX_TOP_K} 的整数，收到 {k!r}")


def _check_unique(candidates: Sequence[FusedCandidate]) -> None:
    ids = [c.id for c in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError("融合候选中存在重复的 Child_Chunk 标识")


def rerank_children(
    original_query: str,
    candidates: Sequence[FusedCandidate],
    reranker: Reranker,
) -> list[RankedChild]:
    """对全部融合候选重排序。

    参数：
        original_query: 用户原始问题（不是改写查询）。
        candidates: 融合候选列表（按融合顺序）；Child_Chunk 标识不得重复。
        reranker: 提供 ``score(query, texts)`` 的打分器。

    返回：
        按 rerank 分数降序的 ``RankedChild`` 列表。集合与输入完全相同（数量相同、无新增、
        无遗漏、无重复），分数相同的子块保持其在 ``candidates`` 中的相对顺序。
        这里不做阈值过滤，也不截断。

    异常：
        候选为空时直接返回空列表，不调用 Reranker（需求 10.7）。
        ``reranker.score`` 抛出的异常原样向上传播；返回分数数量与候选不一致、或含
        非有限值（NaN / 无穷）时抛出 ``ValueError``。调用方据此按 rerank 失败降级。
    """
    if not candidates:
        return []
    _check_unique(candidates)

    scores = list(reranker.score(original_query, [c.content for c in candidates]))
    if len(scores) != len(candidates):
        raise ValueError(
            f"Reranker 返回 {len(scores)} 个分数，与 {len(candidates)} 个候选不一致"
        )
    scores = [float(s) for s in scores]
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("Reranker 返回了非有限分数")

    ranked = [
        RankedChild(
            id=c.id,
            content=c.content,
            score=s,
            fused_score=c.fused_score,
            hits=c.hits,
        )
        for c, s in zip(candidates, scores, strict=True)
    ]
    # sorted 是稳定排序：以 -score 为键，同分保持输入（融合）顺序
    return sorted(ranked, key=lambda r: -r.score)


def filter_by_threshold(
    ranked: Sequence[RankedChild],
    threshold: float | None,
) -> list[RankedChild]:
    """阈值过滤：丢弃分数严格小于阈值的子块，分数等于阈值的保留；阈值为 ``None`` 不过滤。

    保持输入顺序。
    """
    if threshold is None:
        return list(ranked)
    return [r for r in ranked if not r.score < threshold]


def take_top_k(ranked: Sequence[RankedChild], k: int = DEFAULT_TOP_K) -> list[RankedChild]:
    """取前 K 个子块（K 为 1–20 的整数）；数量不足 K 时取全部。"""
    _check_k(k)
    return list(ranked[:k])


def rerank_and_select(
    original_query: str,
    candidates: Sequence[FusedCandidate],
    reranker: Reranker,
    *,
    threshold: float | None = None,
    k: int = DEFAULT_TOP_K,
) -> list[RankedChild]:
    """rerank → 阈值过滤 → 取前 K 的组合，返回送入父块回溯的子块。

    结果可能为空（候选为空，或阈值过滤后无保留）。
    """
    _check_k(k)
    ranked = rerank_children(original_query, candidates, reranker)
    return take_top_k(filter_by_threshold(ranked, threshold), k)


def rank_by_fusion(
    candidates: Sequence[FusedCandidate],
    k: int = DEFAULT_TOP_K,
) -> list[RankedChild]:
    """rerank 降级路径：跳过阈值过滤，取融合顺序的前 K 个子块。

    ``RankedChild.score`` 取融合分数，使后续父块回溯按融合分数排序 Parent。
    """
    _check_k(k)
    return [
        RankedChild(
            id=c.id,
            content=c.content,
            score=c.fused_score,
            fused_score=c.fused_score,
            hits=c.hits,
        )
        for c in candidates[:k]
    ]
