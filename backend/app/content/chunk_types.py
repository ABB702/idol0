"""Chunker 的输出数据类型（设计 5.4，需求 7.1、7.3、7.4、7.7、7.8、7.9）。

所有偏移与长度均按 Unicode 码点计量（Python ``str`` 的下标），偏移相对于
**整篇规范化 Markdown 正文**（绝对偏移）。字段约定：

``ChildChunkPlan``
    * ``content``：Child 全文，**含前置重叠**（对应 ``child_chunks.content``）。
    * ``overlap_len``：``content`` 开头属于前一个 Child 自有文本末尾的重叠长度；
      每个 Parent 的首个 Child 恒为 0。
    * ``start`` / ``end``：Child **自有文本**在正文中的区间，
      即 ``markdown[start:end] == content[overlap_len:]``，
      且 ``markdown[start - overlap_len:end] == content``。
    * ``code_langs``：``content`` 中出现的代码块（或其片段）的语言标注，
      按首次出现顺序去重；无语言标注的代码块不产生条目。

``ParentChunkPlan``
    * ``content``：Parent 全文（Parent 之间无重叠），``markdown[start:end] == content``。
    * ``children``：按顺序号排列的 Child。

``ChunkPlan``
    * ``parents``：按顺序号排列的 Parent；全部 Parent 的 ``content`` 拼接即为正文。

:meth:`ChunkPlan.check_invariants` 以纯函数形式检查属性 P9（覆盖性、顺序号、长度上限）
与 P11（重叠）中不依赖 Markdown 语法的部分，返回违规描述列表，供属性测试直接断言为空；
P10（边界位置）与 P12（代码块完整性）需要结合 Markdown 块结构，由各自测试用
``start`` / ``end`` 偏移与 ``code_langs`` 完成。
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["ChildChunkPlan", "ParentChunkPlan", "ChunkPlan"]


@dataclass(frozen=True)
class ChildChunkPlan:
    seq: int  # 在所属 Parent 内从 1 连续递增
    content: str  # 含前置重叠
    start: int  # 自有文本在正文中的起始偏移（含）
    end: int  # 自有文本在正文中的结束偏移（不含）
    overlap_len: int = 0
    code_langs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # 与数据库约束一致：seq >= 1，0 <= overlap_len <= len(content)
        if self.seq < 1:
            raise ValueError(f"Child 顺序号必须 >= 1: {self.seq}")
        if not 0 <= self.overlap_len <= len(self.content):
            raise ValueError(f"overlap_len 越界: {self.overlap_len} (len={len(self.content)})")

    @property
    def overlap_text(self) -> str:
        return self.content[: self.overlap_len]

    @property
    def own_text(self) -> str:
        return self.content[self.overlap_len :]


@dataclass(frozen=True)
class ParentChunkPlan:
    seq: int  # 在 Document 内从 1 连续递增
    content: str
    start: int
    end: int
    children: tuple[ChildChunkPlan, ...] = ()

    def __post_init__(self) -> None:
        if self.seq < 1:
            raise ValueError(f"Parent 顺序号必须 >= 1: {self.seq}")

    def children_own_text(self) -> str:
        """按顺序号拼接各 Child 去除重叠后的自有文本（P9：应等于 ``content``）。"""
        return "".join(c.own_text for c in sorted(self.children, key=lambda c: c.seq))


@dataclass(frozen=True)
class ChunkPlan:
    parents: tuple[ParentChunkPlan, ...] = ()

    def full_text(self) -> str:
        """按顺序号拼接全部 Parent（P9：应等于规范化 Markdown 正文）。"""
        return "".join(p.content for p in sorted(self.parents, key=lambda p: p.seq))

    def child_count(self) -> int:
        return sum(len(p.children) for p in self.parents)

    def check_invariants(
        self, markdown: str, *, parent_max: int, child_max: int, overlap: int
    ) -> list[str]:
        """检查 P9 / P11 的结构性断言，返回违规描述（空列表表示全部满足）。"""
        errs: list[str] = []
        if [p.seq for p in self.parents] != list(range(1, len(self.parents) + 1)):
            errs.append(f"Parent 顺序号不连续: {[p.seq for p in self.parents]}")
        if self.full_text() != markdown:
            errs.append("Parent 拼接与正文不一致")
        pos = 0
        for p in self.parents:
            tag = f"Parent#{p.seq}"
            if len(p.content) > parent_max:
                errs.append(f"{tag}: 长度 {len(p.content)} 超过 parent_max={parent_max}")
            if (p.start, p.end) != (pos, pos + len(p.content)) or markdown[p.start : p.end] != p.content:
                errs.append(f"{tag}: start/end 与正文不符")
            pos = p.end
            if [c.seq for c in p.children] != list(range(1, len(p.children) + 1)):
                errs.append(f"{tag}: Child 顺序号不连续: {[c.seq for c in p.children]}")
            if p.children_own_text() != p.content:
                errs.append(f"{tag}: Child 去重叠拼接与 Parent 不一致")
            cpos = p.start
            prev = None
            for c in p.children:
                ctag = f"{tag}/Child#{c.seq}"
                if len(c.content) > child_max:
                    errs.append(f"{ctag}: 长度 {len(c.content)} 超过 child_max={child_max}")
                if (c.start, c.end) != (cpos, cpos + len(c.own_text)):
                    errs.append(f"{ctag}: start/end 与自有文本不符")
                cpos = c.end
                if prev is None:
                    if c.overlap_len != 0:
                        errs.append(f"{ctag}: 首个 Child 的 overlap_len 必须为 0")
                else:
                    if c.overlap_len > overlap:
                        errs.append(f"{ctag}: overlap_len={c.overlap_len} 超过配置 {overlap}")
                    if c.overlap_len > len(prev.own_text):
                        errs.append(f"{ctag}: 重叠长度超过前一个 Child 的自有文本")
                    elif c.overlap_text != prev.own_text[len(prev.own_text) - c.overlap_len :]:
                        errs.append(f"{ctag}: 重叠文本不等于前一个 Child 自有文本的末尾")
                prev = c
        return errs
