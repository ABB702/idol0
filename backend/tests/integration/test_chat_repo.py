"""会话与消息仓储（app.db.chat_repo）的集成测试。

**Validates: Requirements 3.3, 3.5, 3.9, 4.7, 11.7**
"""
from __future__ import annotations

import uuid

import psycopg
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.agents.citations import Citation
from app.agents.validation import ContentValidationError
from app.db import chat_repo
from tests.integration.db_support import isolated_conn, run_async


def _citation(n: int, *, title: str = "标题", content: str = "原文") -> Citation:
    return Citation(
        n=n,
        parent_chunk_id=str(uuid.uuid4()),
        title=title,
        site="站点",
        url=f"https://example.com/{n}",
        content=content,
    )


async def _turn(conn: psycopg.AsyncConnection, conv_id: str, question: str, answer: str, status: str):
    user = await chat_repo.save_message(conn, conv_id, "user", question)
    reply = await chat_repo.save_message(
        conn, conv_id, "assistant", answer, reply_to=user.id, status=status
    )
    return user, reply


# --------------------------------------------------------------------------- 会话


async def test_conversation_crud_and_ordering(db_conn: psycopg.AsyncConnection) -> None:
    a = await chat_repo.create_conversation(db_conn, "  第一个  ")
    b = await chat_repo.create_conversation(db_conn, "第二个")
    assert a.title == "第一个"  # 存储去首尾空白后的标题
    assert [c.id for c in await chat_repo.list_conversations(db_conn)] == [b.id, a.id]

    # 重命名刷新最后更新时间，a 排到最前
    renamed = await chat_repo.rename_conversation(db_conn, a.id, "改名")
    assert renamed is not None and renamed.title == "改名" and renamed.updated_at > a.updated_at
    assert [c.id for c in await chat_repo.list_conversations(db_conn)] == [a.id, b.id]

    # 在 b 中保存消息后 b 排到最前
    await chat_repo.save_message(db_conn, b.id, "user", "你好")
    assert [c.id for c in await chat_repo.list_conversations(db_conn)] == [b.id, a.id]

    assert await chat_repo.get_conversation(db_conn, a.id) == renamed
    assert await chat_repo.rename_conversation(db_conn, str(uuid.uuid4()), "x") is None
    assert await chat_repo.delete_conversation(db_conn, a.id) is True
    assert await chat_repo.delete_conversation(db_conn, a.id) is False
    assert await chat_repo.get_conversation(db_conn, a.id) is None


@pytest.mark.parametrize("title", ["", "   ", "x" * 51])
async def test_title_bounds_rejected(db_conn: psycopg.AsyncConnection, title: str) -> None:
    with pytest.raises(ContentValidationError):
        await chat_repo.create_conversation(db_conn, title)
    conv = await chat_repo.create_conversation(db_conn, "x" * 50)  # 上界合法
    with pytest.raises(ContentValidationError):
        await chat_repo.rename_conversation(db_conn, conv.id, title)


async def test_delete_conversation_cascades(db_conn: psycopg.AsyncConnection) -> None:
    conv = await chat_repo.create_conversation(db_conn, "会话")
    _, reply = await _turn(db_conn, conv.id, "问", "答", "completed")
    await chat_repo.save_citations(db_conn, reply.id, [_citation(1)])
    await db_conn.execute(
        "INSERT INTO evaluations (message_id, status, query_text) VALUES (%s::uuid, 'running', '问')",
        (reply.id,),
    )
    assert await chat_repo.delete_conversation(db_conn, conv.id)
    for table in ("messages", "citations", "evaluations"):
        cur = await db_conn.execute(f"SELECT count(*) FROM {table}")  # type: ignore[arg-type]
        assert (await cur.fetchone())[0] == 0


# --------------------------------------------------------------------------- 消息


async def test_save_message_persists_all_reply_fields(db_conn: psycopg.AsyncConnection) -> None:
    conv = await chat_repo.create_conversation(db_conn, "会话")
    user = await chat_repo.save_message(db_conn, conv.id, "user", "  问题  ")
    assert user.content == "问题" and user.status is None and user.reply_to is None

    reply = await chat_repo.save_message(
        db_conn,
        conv.id,
        "assistant",
        "",
        reply_to=user.id,
        status="generating",
    )
    done = await chat_repo.finalize_reply(
        db_conn,
        reply.id,
        content="回答[1]",
        status="completed",
        answer_path="kb",
        route_source="fallback",
        retrieval_status="empty",
    )
    assert (done.status, done.answer_path, done.route_source, done.retrieval_status) == (
        "completed",
        "kb",
        "fallback",
        "empty",
    )
    assert done.seq == reply.seq and done.id == reply.id and done.reply_to == user.id

    failed = await chat_repo.finalize_reply(
        db_conn,
        reply.id,
        content="半截",
        status="failed",
        answer_path="direct",
        route_source="router",
        error_category="timeout",
        error_message="60 秒无响应",
    )
    assert failed.retrieval_status is None  # 整体覆盖，未传入的置空
    assert (failed.error_category, failed.error_message) == ("timeout", "60 秒无响应")
    assert await chat_repo.get_message(db_conn, reply.id) == failed
    assert [m.id for m in await chat_repo.list_messages(db_conn, conv.id)] == [user.id, reply.id]


async def test_save_message_rejects_invalid_arguments(db_conn: psycopg.AsyncConnection) -> None:
    conv = await chat_repo.create_conversation(db_conn, "会话")
    other = await chat_repo.create_conversation(db_conn, "另一个")
    user = await chat_repo.save_message(db_conn, conv.id, "user", "问")
    with pytest.raises(chat_repo.ConversationNotFound):
        await chat_repo.save_message(db_conn, str(uuid.uuid4()), "user", "问")
    with pytest.raises(ContentValidationError):
        await chat_repo.save_message(db_conn, conv.id, "user", "   ")
    with pytest.raises(ValueError):
        await chat_repo.save_message(db_conn, conv.id, "assistant", "答", status="done", reply_to=user.id)
    with pytest.raises(ValueError):
        await chat_repo.save_message(db_conn, conv.id, "assistant", "答")  # 缺 reply_to
    with pytest.raises(ValueError):  # reply_to 属于另一个会话
        await chat_repo.save_message(db_conn, other.id, "assistant", "答", reply_to=user.id)
    with pytest.raises(chat_repo.MessageNotFound):
        await chat_repo.finalize_reply(db_conn, user.id, content="x", status="completed")


# --------------------------------------------------------------------------- 引用快照


async def test_citations_snapshot_roundtrip_and_replace(db_conn: psycopg.AsyncConnection) -> None:
    conv = await chat_repo.create_conversation(db_conn, "会话")
    _, r1 = await _turn(db_conn, conv.id, "问1", "答1", "completed")
    _, r2 = await _turn(db_conn, conv.id, "问2", "答2", "completed")
    c3, c1 = _citation(3, content="代码 `x`\n换行"), _citation(1, title="https://example.com/1")
    await chat_repo.save_citations(db_conn, r1.id, [c3, c1])
    await chat_repo.save_citations(db_conn, r2.id, [_citation(2)])

    assert await chat_repo.get_citations(db_conn, r1.id) == [c1, c3]  # 按编号升序，字段原样往返
    grouped = await chat_repo.get_citations_by_conversation(db_conn, conv.id)
    assert set(grouped) == {r1.id, r2.id} and grouped[r1.id] == [c1, c3]

    await chat_repo.save_citations(db_conn, r1.id, [c1])  # 整体替换
    assert await chat_repo.get_citations(db_conn, r1.id) == [c1]
    await chat_repo.save_citations(db_conn, r1.id, [])
    assert await chat_repo.get_citations(db_conn, r1.id) == []
    assert await chat_repo.get_citations(db_conn, r2.id) != []


async def test_duplicate_citation_number_rolls_back_whole_write(db_conn: psycopg.AsyncConnection) -> None:
    conv = await chat_repo.create_conversation(db_conn, "会话")
    _, reply = await _turn(db_conn, conv.id, "问", "答", "completed")
    original = [_citation(1)]
    await chat_repo.save_citations(db_conn, reply.id, original)
    with pytest.raises(psycopg.errors.UniqueViolation):
        await chat_repo.save_citations(db_conn, reply.id, [_citation(2), _citation(2)])
    assert await chat_repo.get_citations(db_conn, reply.id) == original  # 旧快照保持不变


# --------------------------------------------------------------------------- 重试替换


async def test_replace_failed_reply_keeps_position_and_drops_old_data(
    db_conn: psycopg.AsyncConnection,
) -> None:
    conv = await chat_repo.create_conversation(db_conn, "会话")
    user, failed = await _turn(db_conn, conv.id, "问1", "半截", "failed")
    await chat_repo.save_citations(db_conn, failed.id, [_citation(1)])
    await db_conn.execute(
        "INSERT INTO evaluations (message_id, status, query_text) VALUES (%s::uuid, 'running', '问1')",
        (failed.id,),
    )
    later_user, later_reply = await _turn(db_conn, conv.id, "问2", "答2", "completed")

    new = await chat_repo.replace_failed_reply(
        db_conn, failed.id, content="", status="generating", answer_path="kb", route_source="router"
    )
    assert new.id != failed.id and new.seq == failed.seq and new.reply_to == user.id
    assert (new.status, new.answer_path, new.route_source) == ("generating", "kb", "router")
    assert await chat_repo.get_message(db_conn, failed.id) is None
    assert await chat_repo.get_citations(db_conn, failed.id) == []
    cur = await db_conn.execute("SELECT count(*) FROM evaluations")
    assert (await cur.fetchone())[0] == 0
    # 位置不变：仍排在后续消息之前，且每条用户消息只有一条回复
    ids = [m.id for m in await chat_repo.list_messages(db_conn, conv.id)]
    assert ids == [user.id, new.id, later_user.id, later_reply.id]

    # 只能替换失败的回复；非回复 / 非失败 / 不存在都拒绝且不改动数据
    for target in (user.id, later_reply.id, new.id, str(uuid.uuid4())):
        with pytest.raises(chat_repo.ReplyNotReplaceable):
            await chat_repo.replace_failed_reply(db_conn, target)
    assert [m.id for m in await chat_repo.list_messages(db_conn, conv.id)] == ids


# --------------------------------------------------------------------------- 历史


async def test_get_history_skips_failed_and_limits_turns(db_conn: psycopg.AsyncConnection) -> None:
    conv = await chat_repo.create_conversation(db_conn, "会话")
    users = []
    for i in range(12):
        user, _ = await _turn(db_conn, conv.id, f"问{i}", f"答{i}", "completed" if i != 5 else "failed")
        users.append(user)
    await _turn(db_conn, conv.id, "问-中断", "答-中断", "interrupted")
    current = await chat_repo.save_message(db_conn, conv.id, "user", "当前问题")  # 无回复，不入历史

    history = await chat_repo.get_history(db_conn, conv.id)
    expected = [f"问{i}" for i in range(12) if i != 5] + ["问-中断"]
    assert [t.user for t in history] == expected[-10:]
    assert (await chat_repo.get_history(db_conn, conv.id, max_turns=2))[-1].assistant == "答-中断"
    early = await chat_repo.get_history(db_conn, conv.id, before_seq=users[4].seq)
    assert [t.user for t in early] == [f"问{i}" for i in range(0, 4)]


# --------------------------------------------------------------------------- 属性：数据库历史与纯函数模型一致

_STATUS = st.sampled_from(["completed", "interrupted", "failed", "generating"])
# 排除代理项与 NUL（PostgreSQL text 不接受），且去空白后非空
_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"),
    min_size=1,
    max_size=20,
).filter(lambda s: s.strip())


@settings(max_examples=100, deadline=None)
@given(
    turns=st.lists(st.tuples(_TEXT, _STATUS), max_size=15),
    max_turns=st.integers(min_value=0, max_value=12),
)
def test_history_matches_model(db_dsn: str, turns: list[tuple[str, str]], max_turns: int) -> None:
    """**Validates: Requirements 3.3** —— 任意轮次与状态下，经仓储写入再读取的历史等于按口径过滤后的最近 N 轮。"""

    async def scenario() -> None:
        async with isolated_conn(db_dsn) as conn:
            conv = await chat_repo.create_conversation(conn, "属性测试")
            for idx, (text, status) in enumerate(turns):
                await _turn(conn, conv.id, text, f"答{idx}", status)
            got = await chat_repo.get_history(conn, conv.id, max_turns=max_turns)
            kept = [(t.strip(), f"答{i}") for i, (t, s) in enumerate(turns) if s in ("completed", "interrupted")]
            expected = kept[-max_turns:] if max_turns else []
            assert [(t.user, t.assistant) for t in got] == expected

    run_async(scenario())
