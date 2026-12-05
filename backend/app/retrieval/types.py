"""检索管线共享的数据类型。

对应设计 ChatState 中的 ``candidates`` / ``ranked`` / ``parents``：
- ``FusedCandidate``：RRF 融合后的一条候选子块（带子块文本，供 Reranker 打分）；
- ``RankedChild``：rerank（或降级排序）之后的一条子块；
- ``ContextParent``：回溯去重后、带引用编号的一条检索上下文 Parent。
"""

from __future__ import annotations

from dataclasses import dataclass

from app.retrieval.rrf import Fused

__all__ = ["FusedCandidate", "RankedChild", "ContextParent"]


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    """一条融合候选子块。

    - ``id``：Child_Chunk 标识（``child_chunks.id``）；
    - ``content``：子块文本（含前置重叠），作为 Reranker 的待打分文本；
    - ``fused_score``：RRF 融合分数；
    - ``hits``：命中它的 ``(查询序号, 检索路)`` 对，用于执行轨迹展示。
    """

    id: int
    content: str
    fused_score: float
    hits: tuple[tuple[int, str], ...] = ()

    @classmethod
    def from_fused(cls, fused: Fused, content: str) -> FusedCandidate:
        """由 ``rrf_fuse`` 的输出与子块文本构造候选。"""
        return cls(id=fused.id, content=content, fused_score=fused.score, hits=fused.hits)


@dataclass(frozen=True, slots=True)
class RankedChild:
    """排序后的一条子块。

    - ``score``：排序依据分数。正常路径为 rerank 分数；rerank 降级时为融合分数；
    - ``fused_score`` / ``hits``：沿用融合候选的信息，供轨迹展示。
    """

    id: int
    content: str
    score: float
    fused_score: float = 0.0
    hits: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True, slots=True)
class ContextParent:
    """检索上下文中的一个 Parent_Chunk。

    - ``parent_chunk_id``：Parent_Chunk 标识（UUID 字符串）；
    - ``document_id``：所属 Document 标识（UUID 字符串）；
    - ``title``：文档标题，可能为空（展示时由前端以 URL 代替）；
    - ``site``：来源站点（``documents.source_site``）；
    - ``url``：原文 URL（``documents.source_url``）；
    - ``content``：Parent_Chunk 原文；
    - ``number``：引用编号，在检索上下文中从 1 开始连续；
    - ``best_score``：该 Parent 下命中子块的最高排序分数；
    - ``hit_child_ids``：命中该 Parent 的子块标识（按排名先后）。
    """

    parent_chunk_id: str
    document_id: str
    title: str | None
    site: str
    url: str
    content: str
    number: int
    best_score: float
    hit_child_ids: tuple[int, ...] = ()
