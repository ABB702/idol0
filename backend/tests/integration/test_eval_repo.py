"""评测仓储（app.db.eval_repo）的集成测试。

**Validates: Requirements 17.9, 17.12, 18.4, 18.8**
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import psycopg
import pytest

from app.agents.eval_parse import SCORE_FIELDS, EvalFailureCategory, EvaluationResult
from app.db import chat_repo, eval_repo
from app.db.eval_repo import EvalAttempt, EvaluationNotRunning

TZ = timezone(timedelta(hours=8))


def _result(score: str = "0.80") -> EvaluationResult:
    kwargs: dict[str, object] = {}
    for name in SCORE_FIELDS:
        kwargs[name] = Decimal(score)
        kwargs[f"{name}_reason"] = f"{name} 的理由"
    return EvaluationResult(**kwargs)  # type: ignore[arg-type]


async def _reply(conn: psycopg.AsyncConnection, conv_id: str | None = None) -> chat_repo.Message:
    if conv_id is None:
        conv_id = (await chat_repo.create_conversation(conn, "会话")).id
    user = await chat_repo.save_message(conn, conv_id, "user", "问题")
    return await chat_repo.save_message(
        conn, conv_id, "assistant", "回答", reply_to=user.id, status="completed", answer_path="kb"
    )


async def test_create_complete_roundtrip(db_conn: psycopg.AsyncConnection) -> None:
    reply = await _reply(db_conn)
    assert await eval_repo.get_evaluation(db_conn, reply.id) is None

    rec = await eval_repo.create_evaluation(db_conn, reply.id, "问题", "上下文", "标准答案")
    assert (rec.status, rec.result, rec.completed_at) == ("running", None, None)
    assert (rec.query_text, rec.context_text, rec.ground_truth) == ("问题", "上下文", "标准答案")

    done = await eval_repo.complete_evaluation(
        db_conn, reply.id, _result(), [EvalAttempt(raw="{...}", failure_category=None)]
    )
    assert done.status == "completed" and done.result == _result() and done.completed_at is not None
    assert await eval_repo.get_evaluation(db_conn, reply.id) == done

    with pytest.raises(EvaluationNotRunning):  # 已完成不能再次完成
        await eval_repo.complete_evaluation(db_conn, reply.id, _result())


async def test_fail_keeps_all_raw_outputs_and_no_partial_fields(db_conn: psycopg.AsyncConnection) -> None:
    reply = await _reply(db_conn)
    await eval_repo.create_evaluation(db_conn, reply.id, "问题")
    attempts = [
        EvalAttempt("不是 JSON\x00", EvalFailureCategory.INVALID_JSON),
        EvalAttempt('{"correctness": 2}', EvalFailureCategory.MISSING_FIELD),
        EvalAttempt("", EvalFailureCategory.TIMEOUT),
    ]
    failed = await eval_repo.fail_evaluation(db_conn, reply.id, attempts)
    assert failed.status == "failed" and failed.result is None and failed.completed_at is not None
    assert [a.failure_category for a in failed.attempts] == ["invalid_json", "missing_field", "timeout"]
    assert failed.attempts[0].raw == "不是 JSON\ufffd" and failed.attempts[1].raw == '{"correctness": 2}'

    cur = await db_conn.execute(
        "SELECT correctness, correctness_reason FROM evaluations WHERE message_id = %s::uuid", (reply.id,)
    )
    assert await cur.fetchone() == (None, None)
    assert (await chat_repo.get_message(db_conn, reply.id)).content == "回答"  # 回复内容不变

    with pytest.raises(EvaluationNotRunning):
        await eval_repo.fail_evaluation(db_conn, reply.id, attempts)


async def test_re_evaluate_resets_record(db_conn: psycopg.AsyncConnection) -> None:
    reply = await _reply(db_conn)
    first = await eval_repo.create_evaluation(db_conn, reply.id, "问题")
    await eval_repo.fail_evaluation(db_conn, reply.id, [EvalAttempt("x", "invalid_json")])
    again = await eval_repo.create_evaluation(db_conn, reply.id, "问题")
    assert again.id == first.id and again.status == "running" and again.attempts == ()
    assert again.completed_at is None


async def test_unknown_inputs_rejected(db_conn: psycopg.AsyncConnection) -> None:
    with pytest.raises(chat_repo.MessageNotFound):
        await eval_repo.create_evaluation(db_conn, str(uuid.uuid4()), "问题")
    user = await chat_repo.save_message(
        db_conn, (await chat_repo.create_conversation(db_conn, "c")).id, "user", "问题"
    )
    with pytest.raises(chat_repo.MessageNotFound):  # 用户消息不能被评测
        await eval_repo.create_evaluation(db_conn, user.id, "问题")
    with pytest.raises(EvaluationNotRunning):
        await eval_repo.complete_evaluation(db_conn, str(uuid.uuid4()), _result())
    with pytest.raises(ValueError):
        EvalAttempt("x", "no_such_category")


async def test_delete_conversation_cascades_and_list_by_conversation(db_conn: psycopg.AsyncConnection) -> None:
    conv = await chat_repo.create_conversation(db_conn, "会话")
    r1, r2 = await _reply(db_conn, conv.id), await _reply(db_conn, conv.id)
    await eval_repo.create_evaluation(db_conn, r1.id, "问题")
    await eval_repo.create_evaluation(db_conn, r2.id, "问题")
    await eval_repo.complete_evaluation(db_conn, r2.id, _result())

    listed = await eval_repo.list_evaluations_by_conversation(db_conn, conv.id)
    assert {k: v.status for k, v in listed.items()} == {r1.id: "running", r2.id: "completed"}

    await chat_repo.delete_conversation(db_conn, conv.id)
    assert await eval_repo.get_evaluation(db_conn, r1.id) is None


async def test_get_stats_counts_only_completed_in_window(db_conn: psycopg.AsyncConnection) -> None:
    now = datetime.now(TZ)
    scores = {"a": ("completed", "0.80", timedelta(hours=1)), "b": ("completed", "0.50", timedelta(days=10)),
              "c": ("completed", "0.10", timedelta(days=40)), "d": ("failed", None, timedelta(hours=1))}
    for status, score, age in scores.values():
        reply = await _reply(db_conn)
        await eval_repo.create_evaluation(db_conn, reply.id, "问题")
        if status == "completed":
            await eval_repo.complete_evaluation(db_conn, reply.id, _result(score))
        else:
            await eval_repo.fail_evaluation(db_conn, reply.id, [EvalAttempt("x", "invalid_json")])
        await db_conn.execute(
            "UPDATE evaluations SET completed_at = %s WHERE message_id = %s::uuid", (now - age, reply.id)
        )

    stats = await eval_repo.get_stats(db_conn, now, TZ)
    assert stats.last_7_days.count == 1 and stats.last_7_days.averages["correctness"] == Decimal("0.80")
    assert stats.last_30_days.count == 2 and stats.last_30_days.averages["correctness"] == Decimal("0.65")
