"""评测提示词填充（需求 17.2、17.3、19.5；设计 Property 38）。

以《评价模型提示词》全文为模板（``app.agents.prompts.load_evaluation_template``），
把四项输入填入占位符：

- ``{query}``：用户问题；
- ``{retrieved_context}``：本次回复实际提供给 Answer_Agent 的全部 Parent_Chunk 文本，
  按引用编号顺序拼接，每条格式与 Answer_Agent 的 kb 提示词一致：
  ``[n] 标题｜站点｜URL\\n正文``，条目之间空一行；
- ``{ground_truth}``：标准答案；
- ``{llm_answer}``：模型回答全文。

没有标准答案或检索上下文时对应字段填空字符串。

实现要点：

- 用**单次** ``re.sub`` 同时替换四个占位符，替换值通过回调函数返回，
  因此填入内容中即便含有 ``{query}``、``{llm_answer}`` 等字样也不会被二次展开，
  也不会被当作正则替换串（``\\1``、``\\g<0>``）或 ``str.format`` 语法处理。
  不用 ``str.format``：模板的输出 schema 含花括号，``format`` 会报错。
- 模板中的两条约束原文不做任何改动；除四个占位符位置外，填充结果与模板逐字符相同。
- 评测请求只含一条 user 消息，不带 Answer_Agent 的系统提示词与会话历史（需求 19.5）。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

from app.agents.prompts import get_evaluation_prompt_template
from app.retrieval.types import ContextParent

__all__ = [
    "PLACEHOLDER_RE",
    "build_evaluation_messages",
    "fill_evaluation_prompt",
    "format_retrieved_context",
]

# 与设计文档第 7 节一致的单次替换正则；四个名字与 EVALUATION_PLACEHOLDERS 对应
PLACEHOLDER_RE: Final[re.Pattern[str]] = re.compile(
    r"\{(query|retrieved_context|ground_truth|llm_answer)\}"
)

# 检索资料条目之间的分隔（空一行）
_ENTRY_SEPARATOR: Final[str] = "\n\n"


def format_retrieved_context(parents: Sequence[ContextParent] | None) -> str:
    """把检索上下文的 Parent 列表格式化为与 Answer_Agent 所见一致的资料文本。

    每条为 ``[n] 标题｜站点｜URL\\n正文``，按 ``number`` 升序拼接，条目间空一行。
    标题为 ``None`` 或仅含空白时以原文 URL 代替（与引用来源列表一致）。
    ``parents`` 为 ``None`` 或空时返回空字符串。
    """
    if not parents:
        return ""
    entries: list[str] = []
    for parent in sorted(parents, key=lambda p: p.number):
        title = parent.title if parent.title and parent.title.strip() else parent.url
        entries.append(f"[{parent.number}] {title}｜{parent.site}｜{parent.url}\n{parent.content}")
    return _ENTRY_SEPARATOR.join(entries)


def fill_evaluation_prompt(
    query: str,
    retrieved_context: str | None,
    ground_truth: str | None,
    llm_answer: str,
    *,
    template: str | None = None,
) -> str:
    """用四项输入填充评测提示词模板，返回填充后的完整提示词。

    ``retrieved_context`` 为已格式化的资料文本（见 :func:`format_retrieved_context`），
    ``retrieved_context`` / ``ground_truth`` 为 ``None`` 时按空字符串填入。
    ``template`` 仅供测试注入，默认使用评测提示词模板。
    """
    values = {
        "query": query,
        "retrieved_context": retrieved_context or "",
        "ground_truth": ground_truth or "",
        "llm_answer": llm_answer,
    }
    source = get_evaluation_prompt_template() if template is None else template
    # 回调返回的字符串按字面插入，不做反斜杠转义解析，也不会再次扫描
    return PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], source)


def build_evaluation_messages(
    query: str,
    parents: Sequence[ContextParent] | None,
    ground_truth: str | None,
    llm_answer: str,
) -> list[dict[str, str]]:
    """构造发给评测模型的消息列表：仅一条 user 消息，不含系统提示词与会话历史。"""
    prompt = fill_evaluation_prompt(
        query,
        format_retrieved_context(parents),
        ground_truth,
        llm_answer,
    )
    return [{"role": "user", "content": prompt}]
