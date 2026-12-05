"""Agent 提示词加载模块（需求 4.1、8.1、11.1、15.1、17.2、17.3）。

提示词以 ``.txt`` 文件保存在本目录，用 ``importlib.resources`` 读取，打包后同样可用。

约定的模型输出 JSON 字段：

- Router：``{"route": "simple" | "complex"}``
- Query_Rewriter：``{"queries": [str, ...]}``，最多 2 条
- 过滤与分类：``article_type``、``is_marketing``、``is_lead_gen``、``is_interview_drill``、
  ``official_account_hint``、``topic``、``reason``；保留 / 丢弃与丢弃类别由代码依据这些字段判定
- 日报：``{"summaries": [{"n", "summary"}], "key_points": [{"text", "refs": [int, ...]}]}``
- 评测：见 ``evaluation_prompt.txt`` 的输出 schema（12 个字段）

评测提示词模板必须与 ``启动材料/评价模型提示词.txt`` 逐字节一致，所以按原字节读取后用
``utf-8`` 解码（不做换行转换，也不去除 BOM）；其余提示词按 UTF-8 文本读取。
"""

from __future__ import annotations

from functools import cache
from importlib import resources
from typing import Final, Literal

AnswerVariant = Literal["direct", "kb", "kb_empty", "kb_failed"]

ANSWER_VARIANTS: Final[tuple[AnswerVariant, ...]] = ("direct", "kb", "kb_empty", "kb_failed")

# 评测提示词模板中的四个占位符（需求 17.2）
EVALUATION_PLACEHOLDERS: Final[tuple[str, ...]] = (
    "{query}",
    "{retrieved_context}",
    "{ground_truth}",
    "{llm_answer}",
)

# kb_empty / kb_failed 的固定开头语，由代码先作为首个 token 发出，再让模型作答（设计文档第 7 节）
KB_EMPTY_OPENING: Final[str] = "知识库中未找到相关资料。"
KB_FAILED_OPENING: Final[str] = "本次知识库检索失败。"
NOT_FROM_KB_NOTICE: Final[str] = "以下内容不来自知识库"

_ANSWER_FILES: Final[dict[str, str]] = {
    "direct": "answer_direct.txt",
    "kb": "answer_kb.txt",
    "kb_empty": "answer_kb_empty.txt",
    "kb_failed": "answer_kb_failed.txt",
}


def _read_bytes(filename: str) -> bytes:
    return resources.files(__package__).joinpath(filename).read_bytes()


@cache
def _read_text(filename: str) -> str:
    """读取普通提示词文本（UTF-8，容忍 BOM 与 CRLF，结果去除末尾多余空白行）。"""
    text = _read_bytes(filename).decode("utf-8-sig")
    return text.replace("\r\n", "\n").rstrip("\n") + "\n"


@cache
def load_evaluation_template() -> str:
    """评测提示词模板全文，按原字节读取并解码，不改动任何字符（含 BOM 与换行）。"""
    return _read_bytes("evaluation_prompt.txt").decode("utf-8")


def get_router_prompt() -> str:
    """Router_Agent 系统提示词。"""
    return _read_text("router.txt")


def get_query_rewriter_prompt() -> str:
    """Query_Rewriter 系统提示词。"""
    return _read_text("query_rewriter.txt")


def get_answer_prompt(variant: AnswerVariant) -> str:
    """Answer_Agent 系统提示词，``variant`` 为 direct / kb / kb_empty / kb_failed 之一。"""
    try:
        filename = _ANSWER_FILES[variant]
    except KeyError:
        raise ValueError(f"未知的 Answer 提示词变体: {variant!r}") from None
    return _read_text(filename)


def get_content_filter_prompt() -> str:
    """Content_Filter 与 Topic_Classifier 共用的单次调用系统提示词。"""
    return _read_text("content_filter.txt")


def get_report_summary_prompt() -> str:
    """Report_Generator 的摘要与知识要点系统提示词。"""
    return _read_text("report_summary.txt")


def get_evaluation_prompt_template() -> str:
    """评测提示词模板，等同于 :func:`load_evaluation_template`。"""
    return load_evaluation_template()
