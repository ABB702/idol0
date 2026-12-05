"""属性测试：评测提示词填充（Property 38，需求 17.2、17.3、19.5）。

预言独立于实现：不调用 ``PLACEHOLDER_RE``，而是用 ``str.split`` 在模板的四个占位符字面量处切开，
得到 5 段固定文本；期望的填充结果就是"固定文本段 + 各自的值"按序拼接。因此：

- 四段输入各自原文出现在其占位符位置，且其余位置与模板逐字符相同；
- 输入中的 ``{query}`` 之类文本、反斜杠、``\\g<0>``、花括号、JSON 片段、换行都按字面保留，不被二次展开；
- 模板中的两条约束原文保持不变；
- 消息列表恰含一条 user 消息；没有标准答案或检索上下文时对应字段为空串。
"""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.agents.eval_prompt import (
    build_evaluation_messages,
    fill_evaluation_prompt,
    format_retrieved_context,
)
from app.agents.prompts import EVALUATION_PLACEHOLDERS, load_evaluation_template
from app.retrieval.types import ContextParent

CONSTRAINT_1 = "你只能使用提供的检索上下文作为唯一事实依据，不使用你自身的内部知识"
CONSTRAINT_2 = "如果检索上下文内部存在互相矛盾的信息，你要识别出来"

SETTINGS = settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

# ---------------------------------------------------------------- 模板切分（预言）

TEMPLATE = load_evaluation_template()
Q_PH, CTX_PH, GT_PH, ANS_PH = EVALUATION_PLACEHOLDERS


def _split_template() -> list[str]:
    """按 query、retrieved_context、ground_truth、llm_answer 的出现顺序切成 5 段固定文本。"""
    positions = [TEMPLATE.index(p) for p in EVALUATION_PLACEHOLDERS]
    assert positions == sorted(positions), "模板中占位符顺序应为 query → context → truth → answer"
    for p in EVALUATION_PLACEHOLDERS:
        assert TEMPLATE.count(p) == 1
    pieces: list[str] = []
    rest = TEMPLATE
    for p in EVALUATION_PLACEHOLDERS:
        head, rest = rest.split(p, 1)
        pieces.append(head)
    pieces.append(rest)
    return pieces


PIECES = _split_template()


def _expected(query: str, context: str | None, truth: str | None, answer: str) -> str:
    values = [query, context or "", truth or "", answer]
    out = PIECES[0]
    for value, piece in zip(values, PIECES[1:], strict=True):
        out += value + piece
    return out


# ---------------------------------------------------------------- 策略

_NASTY_FRAGMENTS = st.sampled_from(
    [
        "{query}",
        "{retrieved_context}",
        "{ground_truth}",
        "{llm_answer}",
        "{",
        "}",
        "{}",
        "{0}",
        "{unknown}",
        "\\1",
        "\\g<0>",
        "\\g<query>",
        "\\",
        "\\n",
        "%s",
        "$1",
        "\r\n",
        "\n",
        '{"correctness": 0.5, "reason": "x"}',
        "```json\n{}\n```",
        "<query>",
        "</context>",
    ]
)

# 任意文本：普通字符与"刁钻片段"混合
arbitrary_text = st.lists(
    st.one_of(st.text(max_size=20), _NASTY_FRAGMENTS), max_size=8
).map("".join)

optional_text = st.one_of(st.none(), st.just(""), arbitrary_text)

parent_strategy = st.builds(
    ContextParent,
    parent_chunk_id=st.text(min_size=1, max_size=8),
    document_id=st.text(min_size=1, max_size=8),
    title=st.one_of(st.none(), arbitrary_text),
    site=arbitrary_text,
    url=arbitrary_text,
    content=arbitrary_text,
    number=st.integers(min_value=1, max_value=1000),
    best_score=st.floats(min_value=0, max_value=1, allow_nan=False),
)

parents_strategy = st.one_of(
    st.none(),
    st.lists(parent_strategy, max_size=5, unique_by=lambda p: p.number),
)


# ---------------------------------------------------------------- 属性


@SETTINGS
@given(
    query=arbitrary_text,
    context=optional_text,
    truth=optional_text,
    answer=arbitrary_text,
)
def test_fill_places_each_value_only_at_its_placeholder(
    query: str, context: str | None, truth: str | None, answer: str
) -> None:
    """**Validates: Requirements 17.2, 17.3**"""
    out = fill_evaluation_prompt(query, context, truth, answer)

    # 逐字符等于"固定文本段 + 值"的拼接：四段原文在各自位置，且不被二次展开
    assert out == _expected(query, context, truth, answer)

    # 各段原文按占位符顺序出现在对应位置（以固定文本段为锚点逐段校验）
    cursor = 0
    values = [query, context or "", truth or "", answer]
    for piece, value in zip(PIECES, values + [""], strict=True):
        assert out.startswith(piece, cursor)
        cursor += len(piece)
        assert out.startswith(value, cursor)
        cursor += len(value)
    assert cursor == len(out)


@SETTINGS
@given(
    query=arbitrary_text,
    context=optional_text,
    truth=optional_text,
    answer=arbitrary_text,
)
def test_template_constraints_unchanged(
    query: str, context: str | None, truth: str | None, answer: str
) -> None:
    """**Validates: Requirements 17.2, 17.3**"""
    out = fill_evaluation_prompt(query, context, truth, answer)
    assert CONSTRAINT_1 in TEMPLATE
    assert CONSTRAINT_2 in TEMPLATE
    # 两条约束位于第一个占位符之前，填充不会改动它们
    assert CONSTRAINT_1 in PIECES[0]
    assert CONSTRAINT_2 in PIECES[0]
    assert out.startswith(PIECES[0])
    assert CONSTRAINT_1 in out
    assert CONSTRAINT_2 in out


@SETTINGS
@given(
    query=arbitrary_text,
    parents=parents_strategy,
    truth=optional_text,
    answer=arbitrary_text,
)
def test_messages_contain_single_user_message(
    query: str, parents: list[ContextParent] | None, truth: str | None, answer: str
) -> None:
    """**Validates: Requirements 17.2, 19.5**"""
    messages = build_evaluation_messages(query, parents, truth, answer)

    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    assert all(m["role"] != "system" for m in messages)

    # 资料文本按编号升序、每条 "[n] 标题｜站点｜URL\n正文"、条目间空一行（独立重算）
    entries = []
    for p in sorted(parents or [], key=lambda x: x.number):
        title = p.title if p.title and p.title.strip() else p.url
        entries.append(f"[{p.number}] {title}｜{p.site}｜{p.url}\n{p.content}")
    context = "\n\n".join(entries)
    assert format_retrieved_context(parents) == context

    assert messages[0]["content"] == _expected(query, context, truth, answer)


@SETTINGS
@given(
    query=arbitrary_text,
    answer=arbitrary_text,
    empty_context=st.sampled_from([None, ""]),
    empty_truth=st.sampled_from([None, ""]),
)
def test_missing_truth_and_context_fill_empty_string(
    query: str, answer: str, empty_context: str | None, empty_truth: str | None
) -> None:
    """**Validates: Requirements 17.2, 17.3**"""
    out = fill_evaluation_prompt(query, empty_context, empty_truth, answer)
    assert out == _expected(query, "", "", answer)
    # 空串字段：占位符所在位置两侧的固定文本直接相邻
    assert PIECES[1] + PIECES[2] + PIECES[3] in out

    msgs = build_evaluation_messages(query, None, empty_truth, answer)
    assert msgs[0]["content"] == out
