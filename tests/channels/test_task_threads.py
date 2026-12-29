"""A task's messages in a paired chat read as one thread: later ones reply to its first, and a reply to any of
them answers the question the task is waiting on (issue #182)."""

from __future__ import annotations

import pytest

from tests.channels.conftest import eventually, until
from tests.channels.test_approvals_outside_app import WRITE_A, _approval_messages
from tests.channels.test_approvals_outside_app import _waiting_task as _waiting_for_approval
from tests.channels.test_group_chats import GROUP_ID, OWNER, RAVI, _group, say
from tests.channels.test_task_questions import (
    ASK_FLIGHT,
    ASK_HOTEL,
    RESULT,
    _executor_answer,
    _question_message,
    _waiting_task,
)
from tests.conftest import FakeProvider


@pytest.fixture
def llm() -> FakeProvider:
    return FakeProvider(replies=[ASK_FLIGHT, "Done with the task."], json_replies=[dict(RESULT)])


async def _task_messages(tg, task_id: str) -> list[dict]:
    """The messages delivered for ``task_id`` (not the chat's replies about it)."""
    store = tg.app.channels.store
    return [p for p in tg.api.sent("sendMessage") if await store.task_for_message("telegram", "42", str(p["_id"])) == task_id]


async def test_a_tasks_later_messages_reply_to_its_first(tg, llm):
    await tg.pair(42)
    task_id, _ = await _waiting_task(tg.app, "Book a flight to Goa")
    question = await _question_message(tg, "Which flight should I book?")
    first, *_ = await eventually(lambda: _task_messages(tg, task_id))
    assert first["_id"] == question["_id"] and "reply_parameters" not in first

    await tg.say(42, "The early one please", reply_to_message={"message_id": question["_id"]})
    await tg.app.tasks.drain()
    await until(lambda: any("Task completed" in t for t in tg.api.screen()))
    done = next(p for p in tg.api.sent("sendMessage") if "Task completed" in p["text"])
    await eventually(lambda: tg.app.channels.store.task_for_message("telegram", "42", str(done["_id"])))
    later = (await _task_messages(tg, task_id))[1:]
    assert later and all(
        p["reply_parameters"] == {"message_id": first["_id"], "allow_sending_without_reply": True} for p in later
    )

    # another task starts its own thread
    llm.replies[:] = [ASK_FLIGHT]
    other_id, _ = await _waiting_task(tg.app, "Find a hotel in Goa")
    await until(lambda: any("Find a hotel in Goa" in t for t in tg.api.screen()))
    other_first, *_ = await eventually(lambda: _task_messages(tg, other_id))
    assert "reply_parameters" not in other_first


async def test_a_reply_anywhere_in_the_thread_answers_the_waiting_question(tg, llm):
    await tg.pair(42)
    task_id, _ = await _waiting_task(tg.app, "Book a flight to Goa")
    await _question_message(tg, "Which flight should I book?")
    # an earlier message of the task (a progress note, say), which is not the question
    await tg.app.channels.store.add_task_messages("telegram", "42", ["7001"], task_id=task_id)

    await tg.say(42, "The early one please", reply_to_message={"message_id": 7001})
    await tg.app.tasks.drain()
    assert any("passed your answer to" in t for t in tg.api.screen())
    assert (await tg.app.tasks.get(task_id))["status"] == "completed"
    assert _executor_answer(llm, 1) == "The early one please"

    # with nothing waiting, a reply in the thread is normal chat
    llm.replies[:] = ["Glad to help."]
    await tg.say(42, "Thanks", reply_to_message={"message_id": 7001})
    assert "Glad to help." in tg.api.screen()[-1]


async def test_every_chunk_of_a_long_task_message_stays_in_its_thread(tg):
    await tg.pair(42)
    before = len(tg.api.sent("sendMessage"))
    ids = await tg.ch.send_markdown("42", "word " * 2000, reply_to="1001")  # over Telegram's 4096 characters
    sent = tg.api.sent("sendMessage")[before:]
    assert len(ids) > 1 and len(sent) == len(ids)
    assert all(p["reply_parameters"]["message_id"] == 1001 for p in sent)


async def test_two_waiting_tasks_each_get_the_answer_from_their_own_thread(tg, llm):
    await tg.pair(42)
    llm.replies[:] = [ASK_FLIGHT, ASK_HOTEL, "Done.", "Done."]
    llm.json_replies[:] = [dict(RESULT), dict(RESULT)]
    flight, _ = await _waiting_task(tg.app, "Book a flight to Goa")
    hotel, _ = await _waiting_task(tg.app, "Find a hotel in Goa")
    await _question_message(tg, "Which hotel area do you prefer?")
    store = tg.app.channels.store
    await store.add_task_messages("telegram", "42", ["7001"], task_id=flight)
    await store.add_task_messages("telegram", "42", ["7002"], task_id=hotel)

    await tg.say(42, "Near the beach", reply_to_message={"message_id": 7002})
    await tg.app.tasks.drain()
    assert (await tg.app.tasks.get(hotel))["status"] == "completed"
    assert (await tg.app.tasks.get(flight))["status"] == "waiting_for_user"
    assert _executor_answer(llm, 2) == "Near the beach"

    await tg.say(42, "The early one", reply_to_message={"message_id": 7001})
    await tg.app.tasks.drain()
    assert (await tg.app.tasks.get(flight))["status"] == "completed"
    assert _executor_answer(llm, 3) == "The early one"


async def test_in_a_group_only_the_owner_answers_from_the_thread(tg, llm):
    await _group(tg)
    await tg.app.channels.store.update_chat("telegram", str(GROUP_ID), deliver=True)
    task_id, _ = await _waiting_task(tg.app, "Book a flight to Goa")
    await _question_message(tg, "Which flight should I book?")
    await tg.app.channels.store.add_task_messages("telegram", str(GROUP_ID), ["7001"], task_id=task_id)
    root = {"message_id": 7001, "from": {"id": 1, "is_bot": True, "username": "sentient_test_bot"}}

    await say(tg, RAVI, "@sentient_test_bot the late one", reply_to_message=root)  # ADR 0029
    assert (await tg.app.tasks.get(task_id))["status"] == "waiting_for_user"
    await say(tg, OWNER, "The early one", reply_to_message=root)
    await tg.app.tasks.drain()
    assert (await tg.app.tasks.get(task_id))["status"] == "completed"
    assert _executor_answer(llm, 1) == "The early one"


async def test_a_reply_in_the_thread_never_answers_an_approval(tg, llm):
    await tg.pair(42)
    llm.replies[:] = [WRITE_A, "Just chat."]
    task_id, _ = await _waiting_for_approval(tg.app)
    await until(lambda: bool(_approval_messages(tg, 42)))
    await tg.app.channels.store.add_task_messages("telegram", "42", ["7001"], task_id=task_id)
    await tg.say(42, "always", reply_to_message={"message_id": 7001})
    await tg.app.tasks.drain()
    assert (await tg.app.tasks.get(task_id))["status"] == "waiting_for_user"
    assert await tg.app.approvals.grants.list() == []


async def test_a_long_first_message_threads_its_own_later_parts(tg, monkeypatch):
    await tg.pair(42)
    monkeypatch.setattr(tg.ch, "render", lambda md: ["one", "two", "three"])
    replies = []

    async def chunk(chat_id, text, buttons=None, reply_to=None):
        replies.append((text, reply_to))
        return f"m-{text}"

    monkeypatch.setattr(tg.ch, "send_chunk", chunk)
    await tg.ch.send_markdown("42", "x", thread=True)
    assert replies == [("one", None), ("two", "m-one"), ("three", "m-one")]
    replies.clear()
    await tg.ch.send_markdown("42", "x")  # an ordinary reply doesn't thread
    assert [r for _, r in replies] == [None, None, None]


async def test_a_first_message_cut_off_halfway_still_starts_the_thread(tg, monkeypatch):
    await tg.pair(42)
    monkeypatch.setattr(tg.ch, "render", lambda md: ["one", "two"])

    async def chunk(chat_id, text, buttons=None, reply_to=None):
        if text == "two":
            raise RuntimeError("the network went away")
        return "7100"

    async def where(note):
        return "default"

    monkeypatch.setattr(tg.app.channels, "_task_delivery", where)
    monkeypatch.setattr(tg.ch, "send_chunk", chunk)
    note = {"id": "n1", "kind": "task", "title": "T", "message": "long", "payload": {"task_id": "t-1", "event": "run_completed"}}
    assert await tg.app.channels.deliver_notification(note) == 0  # still a failed delivery
    assert await tg.app.channels.store.task_thread("telegram", "42", "t-1") == "7100"


async def test_a_long_lived_task_keeps_the_start_of_its_thread(tg):
    store = tg.app.channels.store
    await store.add_task_messages("telegram", "42", ["1", "2"], task_id="t-1")
    await store.store.execute("UPDATE channel_task_messages SET created_at = '2020-01-01T00:00:00+00:00'")
    await store.add_task_messages("telegram", "42", ["3"], task_id="t-1")
    assert await store.task_thread("telegram", "42", "t-1") == "1"
    assert await store.task_for_message("telegram", "42", "2") is None  # the rest is still cleaned up


async def test_a_question_that_starts_a_thread_stays_known_as_that_question(tg, monkeypatch):
    store = tg.app.channels.store
    await store.add_question("telegram", "42", ["1", "8"], task_id="t-1", run_id="r-1", request="q1")
    await store.add_task_messages("telegram", "42", ["1"], task_id="t-1")
    await store.store.execute("UPDATE channel_questions SET created_at = '2020-01-01T00:00:00+00:00'")
    await store.add_question("telegram", "42", ["9"], task_id="t-1", run_id="r-1", request="q2")
    assert (await store.question_for("telegram", "42", "1"))["request"] == "q1"
    assert await store.question_for("telegram", "42", "8") is None  # not a thread's start: cleaned up as before

    # a question cut off halfway is remembered as itself too
    async def where(note):
        return "default"

    async def chunk(chat_id, text, buttons=None, reply_to=None):
        if text == "two":
            raise RuntimeError("the network went away")
        return "7200"

    await tg.pair(42)
    monkeypatch.setattr(tg.ch, "render", lambda md: ["one", "two"])
    monkeypatch.setattr(tg.ch, "send_chunk", chunk)
    monkeypatch.setattr(tg.app.channels, "_task_delivery", where)
    await tg.app.channels.deliver_notification({
        "id": "n2", "kind": "task", "title": "T", "message": "Which?",
        "payload": {"task_id": "t-2", "run_id": "r-2", "event": "question", "question": "Which?"},
    })
    assert (await store.question_for("telegram", "42", "7200"))["task_id"] == "t-2"
