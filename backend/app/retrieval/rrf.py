"""RRF（倒数排名融合）。

对应需求 9.3、9.4、9.5：把全部检索查询、全部成功检索路的已排序候选列表
按 Child_Chunk 标识去重并融合为单一候选列表。

确定性与交换律：
- 输入是以 ``(查询序号, 检索路)`` 为键的映射，不存在"BM25 先于稠密"的隐含顺序；
- 每个候选的分数是若干 ``1/(k+rank)`` 项之和，使用 ``math.fsum`` 求和（结果为精确
  舍入的和，与加数顺序无关）；
- 排序键 ``(-score, id)`` 是全序，分数相同按 Child_Chunk 标识升序；
- 命中信息以排序后的元组输出。
因此任意打乱输入映射的键顺序（含交换 BM25 与稠密两路）后，候选集合、每条候选的
融合分数与列表顺序完全不变。
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = ["DEFAULT_RRF_K", "Fused", "rrf_fuse"]

DEFAULT_RRF_K = 60


@dataclass(frozen=True, slots=True)
class Fused:
    """一条融合候选。

    - ``id``：Child_Chunk 标识；
    - ``score``：融合分数（RRF 分数）；
    - ``hits``：命中该候选的 ``(查询序号, 检索路)`` 对，升序排列。
    """

    id: int
    score: float
    hits: tuple[tuple[int, str], ...]

    @property
    def query_indices(self) -> tuple[int, ...]:
        """命中该候选的检索查询序号（去重，升序）。"""
        return tuple(sorted({q for q, _ in self.hits}))

    @property
    def routes(self) -> tuple[str, ...]:
        """命中该候选的检索路（去重，升序，取值 "bm25" / "dense"）。"""
        return tuple(sorted({r for _, r in self.hits}))


def rrf_fuse(
    lists: Mapping[tuple[int, str], Sequence[int]],
    k: int = DEFAULT_RRF_K,
) -> list[Fused]:
    """用 RRF 融合多路已排序候选列表。

    参数：
        lists: 键为 ``(查询序号, 检索路)``（检索路取 "bm25" / "dense"），值为按相关度
            降序排列的 Child_Chunk 标识列表；失败的路不应出现在输入中。
        k: RRF 平滑常数，默认 60，必须为非负整数。

    返回：
        按 ``(-融合分数, Child_Chunk 标识)`` 排序的 ``Fused`` 列表：候选集合等于全部
        输入列表的并集且无重复；长度不超过全部输入列表长度之和（即不超过
        ``检索查询数 × 2 × N``）。空输入返回空列表。

    约定：
        同一输入列表内若出现重复标识，只计首次出现的名次，后续重复项被忽略且不占用名次。
        名次从 1 开始，候选分数 = Σ 1 / (k + rank)。
    """
    if k < 0:
        raise ValueError(f"k 必须为非负整数，收到 {k}")

    terms: dict[int, list[float]] = defaultdict(list)
    hits: dict[int, set[tuple[int, str]]] = defaultdict(set)
    for key, ids in lists.items():
        seen: set[int] = set()
        rank = 0
        for cid in ids:
            if cid in seen:
                continue
            seen.add(cid)
            rank += 1
            terms[cid].append(1.0 / (k + rank))
            hits[cid].add(key)

    fused = [
        Fused(id=cid, score=math.fsum(ts), hits=tuple(sorted(hits[cid])))
        for cid, ts in terms.items()
    ]
    fused.sort(key=lambda f: (-f.score, f.id))
    return fused
