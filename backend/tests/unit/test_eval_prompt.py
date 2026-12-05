"""评测提示词填充的单元测试（需求 17.2、17.3、19.5）。"""

from __future__ import annotations

from app.agents.eval_prompt import (
    build_evaluation_messages,
    fill_evaluation_prompt,
    format_retrieved_context,
)
from app.agents.prompts import EVALUATION_PLACEHOLDERS, load_evaluation_template
from app.retrieval.types import ContextParent

CONSTRAINT_1 = "你只能使用提供的检索上下文作为唯一事实依据，不使用你自身的内部知识"
CONSTRAINT_2 = "如果检索上下文内部存在互相矛盾的信息，你要识别出来"


def _parent(n: int, title: str | None = "标题", content: str = "正文") -> ContextParent:
    return ContextParent(
        parent_chunk_id=f"p{n}",
        document_id=f"d{n}",
        title=title,
        site="站点",
        url=f"https://example.com/{n}",
        content=content,
        number=n,
        best_score=0.5,
    )


def test_all_placeholders_replaced() -> None:
    out = fill_evaluation_prompt("Q-问题", "CTX-上下文", "GT-标准", "ANS-回答")
    for placeholder in EVALUATION_PLACEHOLDERS:
        assert placeholder not in out
    assert "<query> Q-问题 </query>" in out
    assert "<context> CTX-上下文 </context>" in out
    assert "<ground_truth> GT-标准 </ground_truth>" in out
    assert " ANS-回答 " in out.splitlines()


def test_values_containing_placeholders_are_not_expanded_again() -> None:
    out = fill_evaluation_prompt(
        "问 {llm_answer} {ground_truth}",
        "上下文 {query} {retrieved_context}",
        "标准 {llm_answer}",
        "回答 {query} {retrieved_context} {ground_truth} {llm_answer}",
    )
    assert "<query> 问 {llm_answer} {ground_truth} </query>" in out
    assert "<context> 上下文 {query} {retrieved_context} </context>" in out
    assert "<ground_truth> 标准 {llm_answer} </ground_truth>" in out
    assert " 回答 {query} {retrieved_context} {ground_truth} {llm_answer} " in out.splitlines()


def test_empty_context_and_ground_truth_fill_empty_string() -> None:
    for context, truth in [(None, None), ("", ""), (None, ""), ("", None)]:
        out = fill_evaluation_prompt("Q", context, truth, "A")
        assert "<context>  </context>" in out
        assert "<ground_truth>  </ground_truth>" in out
    msgs = build_evaluation_messages("Q", None, None, "A")
    assert "<context>  </context>" in msgs[0]["content"]
    assert "<ground_truth>  </ground_truth>" in msgs[0]["content"]
    assert "<context>  </context>" in build_evaluation_messages("Q", [], "GT", "A")[0]["content"]


def test_only_single_user_message() -> None:
    msgs = build_evaluation_messages("Q", [_parent(1)], "GT", "A")
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"
    assert set(msgs[0]) == {"role", "content"}
    assert msgs[0]["content"] == fill_evaluation_prompt("Q", format_retrieved_context([_parent(1)]), "GT", "A")


def test_output_identical_to_template_outside_placeholders() -> None:
    template = load_evaluation_template()
    values = {
        "{query}": "\x01Q\x01",
        "{retrieved_context}": "\x02C\x02",
        "{ground_truth}": "\x03G\x03",
        "{llm_answer}": "\x04A\x04",
    }
    out = fill_evaluation_prompt("\x01Q\x01", "\x02C\x02", "\x03G\x03", "\x04A\x04")
    restored = out
    for placeholder, value in values.items():
        assert restored.count(value) == template.count(placeholder) == 1
        restored = restored.replace(value, placeholder)
    assert restored == template


def test_special_characters_are_inserted_literally() -> None:
    tricky = {
        "query": r"\1 \g<0> \\ $1 ${x} %s {} {0} {{x}} {Query} {QUERY} \n",
        "context": r"\g<1> $ {retrieved_context_x} {retrieved context} JSON: {"
        + '"a": [1, 2]}',
        "truth": "\\",
        "answer": "(?P<x>.*) [a-z]+ \\d $$ {llm_answer",
    }
    out = fill_evaluation_prompt(tricky["query"], tricky["context"], tricky["truth"], tricky["answer"])
    assert f"<query> {tricky['query']} </query>" in out
    assert f"<context> {tricky['context']} </context>" in out
    assert f"<ground_truth> {tricky['truth']} </ground_truth>" in out
    assert f" {tricky['answer']} " in out.splitlines()


def test_non_matching_braces_in_template_untouched() -> None:
    template = '{"a": "{Query}", "b": "{query_x}", "c": "{}", "d": "{query}"}'
    assert fill_evaluation_prompt("Q", "C", "G", "A", template=template) == (
        '{"a": "{Query}", "b": "{query_x}", "c": "{}", "d": "Q"}'
    )


def test_constraints_preserved_verbatim() -> None:
    out = fill_evaluation_prompt("Q", "C", "G", "A")
    assert CONSTRAINT_1 in out
    assert CONSTRAINT_2 in out
    content = build_evaluation_messages("Q", [_parent(1)], None, "A")[0]["content"]
    assert CONSTRAINT_1 in content
    assert CONSTRAINT_2 in content
    # 输出 schema 的花括号仍在
    assert '"correctness": float' in out


def test_format_retrieved_context_matches_answer_agent_format() -> None:
    text = format_retrieved_context([_parent(1, "T1", "正文1"), _parent(2, "T2", "正文2\n第二行")])
    assert text == (
        "[1] T1｜站点｜https://example.com/1\n正文1\n\n[2] T2｜站点｜https://example.com/2\n正文2\n第二行"
    )


def test_format_retrieved_context_sorted_by_number_and_title_fallback() -> None:
    text = format_retrieved_context([_parent(2, None, "b"), _parent(1, "  ", "a")])
    assert text == (
        "[1] https://example.com/1｜站点｜https://example.com/1\na\n\n"
        "[2] https://example.com/2｜站点｜https://example.com/2\nb"
    )


def test_format_retrieved_context_empty() -> None:
    assert format_retrieved_context(None) == ""
    assert format_retrieved_context([]) == ""
