"""父块回溯（small-to-big）。

对应需求 7.11、10.2、11.1 与设计 6.5：
- 把保留的 Child_Chunk 映射回所属 Parent_Chunk 并去重；
- 按"该 Parent 下命中子块的最高分数"降序排列，同分按 Parent 标识升序；
- 引用编号从 1 开始连续；
- 检索上下文中的 Parent 数量不超过 K（调用方先取前 K 个子块再回溯，每个子块至多映射到
  一个 Parent，因此 Parent 数不会超过子块数）；
- ``context_char_budget``：总字符数超出预算时，从排名最低的 Parent 开始整块舍弃，
  保留的 Parent 编号仍从 1 连续。

数据库访问：``fetch_parents_by_child_ids`` 使用 psycopg3 异步连接与手写 SQL，
表 / 列名取自设计文档"数据模型"（``child_chunks``、``parent_chunks``、``documents``）。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.retrieval.types import ContextParent, RankedChild

if TYPE_CHECKING:
    from psycopg import AsyncConnection

__all__ = [
    "DEFAULT_CONTEXT_CHAR_BUDGET",
    "BacktrackResult",
    "ParentRecord",
    "backtrack",
    "backtrack_parents",
    "fetch_parents_by_child_ids",
]

DEFAULT_CONTEXT_CHAR_BUDGET = 30000

# 按 Child 标识批量取所属 Parent 及其文档元数据。
# 复合外键 (parent_id, document_id) 保证子块、Parent、Document 三者一致。
FETCH_PARENTS_SQL = """
SELECT c.id          AS child_id,
       p.id          AS parent_id,
       p.document_id AS document_id,
       d.title       AS title,
       d.source_site AS site,
       d.source_url  AS url,
       p.content     AS content
FROM child_chunks c
JOIN parent_chunks p ON p.id = c.parent_id AND p.document_id = c.document_id
JOIN documents d     ON d.id = p.document_id
WHERE c.id = ANY(%s::bigint[])
"""


@dataclass(frozen=True, slots=True)
class ParentRecord:
    """从数据库取回的一个 Parent_Chunk 及其文档元数据（尚未编号）。"""

    parent_chunk_id: str
    document_id: str
    title: str | None
    site: str
    url: str
    content: str


@dataclass(frozen=True, slots=True)
class BacktrackResult:
    """父块回溯的结果。

    - ``parents``：检索上下文，编号 1..m 连续；
    - ``dropped_parent_ids``：因 ``context_char_budget`` 被整块舍弃的 Parent 标识（按排名先后），
      供执行轨迹记录；
    - ``missing_child_ids``：数据库中找不到所属 Parent 的子块（例如文档在检索后被删除），
      这些子块被跳过；
    - ``first_exceeds_budget``：排名第一的 Parent 本身就超出预算。此时仍保留它（整块，
      不截断），保证上下文至少有一个 Parent。配置校验保证预算不小于 Parent 长度上限，
      正常情况下不会出现。
    """

    parents: tuple[ContextParent, ...]
    dropped_parent_ids: tuple[str, ...] = ()
    missing_child_ids: tuple[int, ...] = ()
    first_exceeds_budget: bool = False


async def fetch_parents_by_child_ids(
    conn: AsyncConnection,
    child_ids: Iterable[int],
) -> dict[int, ParentRecord]:
    """按 Child 标识批量取所属 Parent，返回 ``{child_id: ParentRecord}``。

    库中不存在的 Child 标识不出现在结果里。输入为空时不访问数据库。
    """
    ids = sorted(set(child_ids))
    if not ids:
        return {}
    async with conn.cursor() as cur:
        await cur.execute(FETCH_PARENTS_SQL, (ids,))
        rows = await cur.fetchall()
    return {
        int(child_id): ParentRecord(
            parent_chunk_id=str(parent_id),
            document_id=str(document_id),
            title=title,
            site=site,
            url=url,
            content=content,
        )
        for child_id, parent_id, document_id, title, site, url, content in rows
    }


def backtrack_parents(
    children: Sequence[RankedChild],
    parent_of: Mapping[int, ParentRecord],
    *,
    context_char_budget: int = DEFAULT_CONTEXT_CHAR_BUDGET,
) -> BacktrackResult:
    """把（已取前 K 的）子块回溯为带编号的检索上下文。

    参数：
        children: 保留的子块（rerank 后阈值过滤并取前 K；降级时为融合顺序前 K，
            ``score`` 为融合分数）。其数量即 K 的上界，Parent 数不会超过它。
        parent_of: ``{child_id: ParentRecord}``，通常来自 ``fetch_parents_by_child_ids``。
        context_char_budget: 检索上下文的字符预算（Parent 内容 ``len`` 之和）。

    返回：
        ``BacktrackResult``。无子块（或全部找不到 Parent）时 ``parents`` 为空。
    """
    if context_char_budget < 0:
        raise ValueError(f"context_char_budget 不能为负，收到 {context_char_budget}")

    best: dict[str, float] = {}
    record_of: dict[str, ParentRecord] = {}
    hit_ids: dict[str, list[int]] = {}
    missing: list[int] = []
    for child in children:
        rec = parent_of.get(child.id)
        if rec is None:
            missing.append(child.id)
            continue
        pid = rec.parent_chunk_id
        if pid not in record_of:
            record_of[pid] = rec
            best[pid] = child.score
            hit_ids[pid] = []
        elif child.score > best[pid]:
            best[pid] = child.score
        if child.id not in hit_ids[pid]:
            hit_ids[pid].append(child.id)

    # 最高分降序，同分按 Parent 标识升序
    order = sorted(record_of, key=lambda pid: (-best[pid], pid))

    kept: list[str] = []
    dropped: list[str] = []
    used = 0
    first_exceeds = False
    for index, pid in enumerate(order):
        size = len(record_of[pid].content)
        if index == 0:
            kept.append(pid)  # 排名第一的 Parent 始终保留
            used = size
            first_exceeds = size > context_char_budget
        elif not dropped and used + size <= context_char_budget:
            kept.append(pid)
            used += size
        else:
            # 从最低排名起整块舍弃：一旦某个 Parent 放不下，其后更低排名的也全部舍弃
            dropped.append(pid)

    parents = tuple(
        ContextParent(
            parent_chunk_id=pid,
            document_id=record_of[pid].document_id,
            title=record_of[pid].title,
            site=record_of[pid].site,
            url=record_of[pid].url,
            content=record_of[pid].content,
            number=number,
            best_score=best[pid],
            hit_child_ids=tuple(hit_ids[pid]),
        )
        for number, pid in enumerate(kept, start=1)
    )
    return BacktrackResult(
        parents=parents,
        dropped_parent_ids=tuple(dropped),
        missing_child_ids=tuple(missing),
        first_exceeds_budget=first_exceeds,
    )


async def backtrack(
    conn: AsyncConnection,
    children: Sequence[RankedChild],
    *,
    context_char_budget: int = DEFAULT_CONTEXT_CHAR_BUDGET,
) -> BacktrackResult:
    """取库内 Parent 并回溯：``fetch_parents_by_child_ids`` + ``backtrack_parents``。"""
    parent_of = await fetch_parents_by_child_ids(conn, (c.id for c in children))
    return backtrack_parents(children, parent_of, context_char_budget=context_char_budget)
