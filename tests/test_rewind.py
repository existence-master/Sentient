"""Rewind a chat to an earlier message, and fork it (#188)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from sentient import paths
from sentient.agent import incognito, rewind
from sentient.app import SentientApp
from sentient.gateway.app import create_app
from sentient.tools.base import Risk, Tool, ToolPlugin, tool
from tests.conftest import FakeProvider, tool_call


@tool("post_note", risk=Risk.write)
async def post_note(ctx, text: str) -> dict:
    """Post a note."""
    return {"ok": True}


class Notes(ToolPlugin):
    id = "notes"
    display_name = "Notes"
    description = "Notes"

    @property
    def tools(self) -> list[Tool]:
        return [post_note]


@pytest.fixture
async def app(config, isolated_home):
    config.tools.approvals.mode = "off"
    a = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "rewind.db", enable_background=False)
    await a.start()
    a.registry.register(Notes())
    yield a
    await a.stop()


async def say(app, sid: str, text: str, *replies) -> None:
    app.llm.replies[:] = list(replies)
    async for _ in app.agent.run_turn(sid, text, channel="desktop"):
        pass


async def chat(app) -> str:
    """Three turns; Sentient posts a note in the second."""
    sid = await app.store.create_session(channel="desktop", title="Trip")
    await say(app, sid, "We go to Goa", "Goa it is.")
    await say(app, sid, "Post it", [tool_call("post_note", text="Goa")], "Posted.")
    await say(app, sid, "Book the train", "Which day?")
    return sid


async def texts(app, sid: str) -> list[str]:
    return [m["content"] for m in await app.store.recent_messages(sid, 100) if m["role"] in {"user", "assistant"} and m["content"]]


async def message(app, sid: str, text: str) -> str:
    return next(m["id"] for m in await app.store.recent_messages(sid, 100) if m["content"] == text)


async def did(app) -> list[dict]:
    """What Activity shows Sentient did in chats."""
    return (await app.timeline.past(kinds=["chat"]))["items"]


def sent_to_model(app) -> str:
    return str(app.llm.calls[-1]["messages"])


async def test_rewinding_takes_the_later_turns_out_of_what_the_model_sees_and_undo_puts_them_back(app):
    sid = await chat(app)
    await app.store.execute("UPDATE sessions SET context_summary = 'Posted it', context_upto = 'x' WHERE id = ?", (sid,))
    res = await rewind.rewind(app, sid, await message(app, sid, "Post it"))
    assert (res["text"], res["attachments"], res["removed"], res["done"]) == ("Post it", [], 2, 1)
    assert await texts(app, sid) == ["We go to Goa", "Goa it is."]
    assert (await app.store.get_session(sid))["context_summary"] is None
    assert [s["id"] for s in await app.store.list_sessions()] == [sid]  # the part set aside is no chat in the list
    assert [i["ref"]["id"] for i in await did(app)] == [sid]  # what Sentient did there still shows in Activity
    # but what the user took back isn't found or learned from
    assert await app.store.search_messages("train") == []
    assert [m["content"] for m in await app.memory.episodic.messages_between("2020-01-01", "2100-01-01")] == ["We go to Goa", "Goa it is."]

    await rewind.undo(app, sid, res["rewound_id"])
    assert await texts(app, sid) == ["We go to Goa", "Goa it is.", "Post it", "Posted.", "Book the train", "Which day?"]
    assert (await app.store.get_session(sid))["context_summary"] == "Posted it"
    assert await app.store.get_session(res["rewound_id"]) is None
    assert await app.store.search_messages("train")

    res = await rewind.rewind(app, sid, await message(app, sid, "Post it"))
    await say(app, sid, "Never mind, Pune instead", "Pune it is.")
    assert "Goa it is." in sent_to_model(app) and "Posted." not in sent_to_model(app) and "train" not in sent_to_model(app)
    with pytest.raises(rewind.CantRewind, match="went on since"):
        await rewind.undo(app, sid, res["rewound_id"])
    await app.delete_chat(sid)
    assert await app.store.get_session(res["rewound_id"]) is None  # deleting the chat deletes that part too


async def test_a_fork_is_a_new_chat_and_its_copies_count_only_once(app):
    sid = await chat(app)
    await app.store.execute("UPDATE sessions SET untrusted = 'Gmail', visited_hosts = '[\"a.example\"]' WHERE id = ?", (sid,))
    new = await rewind.fork(app, sid, await message(app, sid, "Posted."))
    assert await texts(app, new) == ["We go to Goa", "Goa it is.", "Post it", "Posted."]
    assert len(await texts(app, sid)) == 6  # the first chat is as it was
    forked = await app.store.get_session(new)
    assert (forked["title"], forked["channel"], forked["untrusted"]) == ("Trip (2)", "desktop", "Gmail")
    assert forked["visited_hosts"] == '["a.example"]'

    await say(app, new, "Post it again", "Not twice.")
    assert "Posted." in sent_to_model(app) and "train" not in sent_to_model(app)
    assert len(await did(app)) == 1
    assert [m["session_id"] for m in await app.store.search_messages("posted")] == [sid]
    assert not [m for _, chunk in await app.memory.episodic.pending_chunks() for m in chunk if m["session_id"] == new and m["content"] == "Posted."]

    again = await rewind.fork(app, new)  # a fork of the fork, all of it
    assert (await app.store.get_session(again))["title"] == "Trip (3)"
    assert (await texts(app, again))[-1] == "Not twice."
    await app.delete_chat(sid)
    assert await app.store.search_messages("train") == []
    assert await app.store.search_messages("posted")  # the message it copied is gone, so now the copy is found


async def test_a_fork_keeps_what_the_chat_was(app):
    sid = await app.store.create_session(channel="desktop", incognito=True, model="lm_studio/x", memory_scope="work")
    await say(app, sid, "Hello", "Hi.")
    forked = await app.store.get_session(await rewind.fork(app, sid))
    assert (forked["incognito"], forked["model"], forked["memory_scope"]) == (1, "lm_studio/x", "work")


async def test_where_a_chat_cant_be_rewound(app, monkeypatch):
    sid = await chat(app)
    with pytest.raises(rewind.CantRewind, match="your own messages"):
        await rewind.rewind(app, sid, await message(app, sid, "Posted."))
    steer = await app.store.add_message(sid, "user", "and hurry", interjection=True)
    with pytest.raises(rewind.CantRewind, match="your own messages"):
        await rewind.rewind(app, sid, steer)
    with pytest.raises(rewind.NotFound):
        await rewind.rewind(app, sid, "nope")
    with pytest.raises(rewind.NotFound):
        await rewind.undo(app, sid, sid)
    first = await message(app, sid, "We go to Goa")
    with monkeypatch.context() as m:
        m.setattr(app.agent, "is_busy", lambda s: True)
        with pytest.raises(rewind.CantRewind, match="still replying"):
            await rewind.rewind(app, sid, first)
    await app.store.execute("UPDATE messages SET name = 'api' WHERE id = ?", (first,))
    assert (await rewind.rewind(app, sid, first))["text"] == ""  # another app wrote it: never the user's next message
    mcp = await app.store.create_session(channel="mcp")
    with pytest.raises(rewind.CantRewind, match="Another app"):
        await rewind.fork(app, mcp)


async def test_it_counts_what_stays_done(app):
    sid = await app.store.create_session(channel="desktop")
    first = await app.store.add_message(sid, "user", "Do all that")
    for name, result in {"set_reminder": "{}", "memory_remember": "{}", "memory_search": "{}", "delegate_task": "{}",
                         "post_note": '{"error": "no"}', "gone_tool": "{}"}.items():
        await app.store.add_message(sid, "tool", result, name=name, tool_call_id=name)
    handed = json.dumps({"handed_off": True, "message": "The user does this."})  # Sentient never did it
    await app.store.add_message(sid, "tool", handed, name="post_note", tool_call_id="handed")
    assert (await rewind.rewind(app, sid, first))["done"] == 2


async def test_a_summary_written_meanwhile_doesnt_bring_the_turns_back(app):
    app.config.chat.compress_after_messages = 10
    app.config.chat.history_window = 4
    sid = await app.store.create_session(channel="desktop")
    for i in range(10):
        await app.store.add_message(sid, "user", f"question {i}")
        await app.store.add_message(sid, "assistant", f"answer {i}")
    first = await message(app, sid, "question 1")

    async def slow(role, messages, **kwargs):
        await rewind.rewind(app, sid, first)
        return "Goal: all ten questions\nDecisions: many"

    app.llm.complete_text = slow
    await app.agent._maybe_compress(sid, flush=False)
    assert (await app.store.get_session(sid))["context_summary"] is None
    assert await texts(app, sid) == ["question 0", "answer 0"]


async def test_a_message_sent_while_the_turns_move_waits(app, monkeypatch):
    sid = await chat(app)
    first, execute, sent = await message(app, sid, "Post it"), app.store.execute, []

    async def slow(sql, *args):
        if sql.startswith("INSERT INTO sessions") and not sent:
            sent.append(asyncio.create_task(say(app, sid, "Pune then", "Pune it is.")))
            await asyncio.sleep(0.05)
        return await execute(sql, *args)

    monkeypatch.setattr(app.store, "execute", slow)
    await rewind.rewind(app, sid, first)
    await sent[0]
    assert await texts(app, sid) == ["We go to Goa", "Goa it is.", "Pune then", "Pune it is."]
    assert not app.agent.is_busy(sid) and not app.agent._holds


async def test_nothing_is_learned_from_a_turn_taken_back_while_it_was_read(app):
    sid = await chat(app)
    first, last = await message(app, sid, "We go to Goa"), await message(app, sid, "Book the train")
    kept = []

    async def remember(fact, **kwargs):
        kept.append(fact)
        if fact == "Likes trains":  # the first one is saved, then the user goes back
            await rewind.rewind(app, sid, last)
        return {"action": "ADD", "id": fact, "content": fact}

    app.agent.memory.remember = remember

    async def facts(text, username):
        return ["Likes trains", "Travels on Friday"]

    app.agent.memory.extract_facts = facts
    await app.agent._extract("Book the train for Friday please", None, sid, message_id=last)
    assert kept == ["Likes trains"]
    await app.agent._extract("We go to Goa this year", None, sid, message_id=first)
    assert kept == ["Likes trains", "Likes trains", "Travels on Friday"]


async def test_a_turn_taken_back_says_nothing_about_its_skill(app, monkeypatch):
    evolution, outcomes = app.evolution, []

    async def outcome(name, ok, store, **kwargs):
        outcomes.append((name, ok))

    async def corrected(reply, text):
        return "the wrong day"

    async def no_repair(name, **kwargs):
        return None

    monkeypatch.setattr(app.skills, "record_outcome", outcome)
    monkeypatch.setattr(evolution, "detect_correction", corrected)
    monkeypatch.setattr(evolution, "repair_skill", no_repair)
    sid = await chat(app)

    def turn(turn_id: str, reply: str | None, text: str, skills=("travel",)) -> dict:
        return {"session_id": sid, "turn_id": turn_id, "message_id": reply, "user_text": text, "skills_viewed": list(skills), "reply": "x"}

    booked = turn("t1", await message(app, sid, "Which day?"), "Book the train")
    await evolution._on_turn(booked)
    await rewind.rewind(app, sid, await message(app, sid, "Book the train"))
    await say(app, sid, "No, book the bus", "Booked.")
    await evolution._on_turn(turn("t2", await message(app, sid, "Booked."), "No, book the bus", ()))
    await evolution._on_turn(booked)  # its own handler can also run only after the rewind
    assert outcomes == [("travel", True)] and not evolution._last_skill_turn


async def test_after_going_back_twice_the_newest_is_undone_first(app):
    sid = await chat(app)
    one = await rewind.rewind(app, sid, await message(app, sid, "Book the train"))
    two = await rewind.rewind(app, sid, await message(app, sid, "Post it"))
    with pytest.raises(rewind.CantRewind, match="Undo that first"):
        await rewind.undo(app, sid, one["rewound_id"])
    await rewind.undo(app, sid, two["rewound_id"])
    await rewind.undo(app, sid, one["rewound_id"])
    assert (await texts(app, sid))[-2:] == ["Book the train", "Which day?"]


async def test_one_of_a_message_and_its_copies_is_found(app):
    sid = await chat(app)
    b, c = await rewind.fork(app, sid), await rewind.fork(app, sid)

    async def found() -> list[str]:
        by_date = [m["session_id"] for m in await app.memory.episodic.messages_between("2020-01-01", "2100-01-01") if m["content"] == "Book the train"]
        assert by_date == [m["session_id"] for m in await app.store.search_messages("train")]
        return by_date

    assert await found() == [sid]
    res = await rewind.rewind(app, sid, await message(app, sid, "Book the train"))
    assert await found() == [b]
    await rewind.undo(app, sid, res["rewound_id"])
    await app.delete_chat(sid)
    assert await found() == [b]
    await app.delete_chat(b)
    assert await found() == [c]


async def test_a_forked_incognito_chat_keeps_its_files_when_the_first_is_closed(app):
    sid = await app.store.create_session(channel="desktop", incognito=True)
    files = paths.files_dir()
    result, other = f"{incognito.outputs_folder(sid)}/page.txt", f"{incognito.outputs_folder(sid)}/later.txt"
    for name in ("selections/part.txt", result, other):
        (files / name).parent.mkdir(parents=True, exist_ok=True)
        (files / name).write_text(name, encoding="utf-8")
    await app.store.add_message(sid, "user", "What is this?", attachments=["selections\\part.txt"])
    await app.store.add_message(sid, "tool", json.dumps({"saved_to": result}), name="web_fetch", tool_call_id="c1")
    last = await app.store.add_message(sid, "assistant", "A page.")
    await app.store.add_message(sid, "user", "And this?")
    await app.store.add_message(sid, "tool", json.dumps({"saved_to": other}), name="web_fetch", tool_call_id="c2")
    new = await rewind.fork(app, sid, last)
    await app.delete_chat(sid)
    rows = await app.store.recent_messages(new, 100)
    [attached], saved = rows[0]["attachments"], json.loads(rows[1]["content"])["saved_to"]
    assert (files / attached).read_text(encoding="utf-8") == "selections/part.txt" and saved.startswith(incognito.outputs_folder(new))
    assert (files / saved).read_text(encoding="utf-8") == result
    assert not (files / result).exists() and len(list((files / incognito.outputs_folder(new)).iterdir())) == 1
    await app.delete_chat(new)
    assert not (files / attached).exists() and not (files / saved).exists()


async def test_a_forced_skill_review_leaves_copies_out(app, monkeypatch):
    sid = await chat(app)
    new = await rewind.fork(app, sid)
    app.config.evolution.min_tool_calls_for_review = 1
    assert await app.evolution.review_session(new, force=True) == {"reviewed": False, "decision": "skipped"}


async def test_the_routes(app):
    sid = await chat(app)
    api = create_app(app)
    api.state.sentient, api.state.token = app, "t"  # the lifespan would start the app again
    to = httpx.ASGITransport(app=api)
    async with httpx.AsyncClient(transport=to, base_url="http://127.0.0.1", headers={"Authorization": "Bearer t"}) as client:
        res = await client.post(f"/api/sessions/{sid}/rewind", json={"message_id": await message(app, sid, "Book the train")})
        assert res.status_code == 200 and res.json()["text"] == "Book the train" and res.json()["done"] == 0
        undo = {"rewound_id": res.json()["rewound_id"]}
        assert (await client.post(f"/api/sessions/{sid}/rewind/undo", json=undo)).json() == {"ok": True}
        assert (await client.post(f"/api/sessions/{sid}/rewind/undo", json=undo)).status_code == 404
        assert (await client.post(f"/api/sessions/{sid}/fork")).json()["session_id"] != sid
        assert (await client.post("/api/sessions/nope/fork", json={})).status_code == 404
        wrong = await client.post(f"/api/sessions/{sid}/rewind", json={"message_id": await message(app, sid, "Which day?")})
        assert wrong.status_code == 409 and "your own messages" in wrong.json()["detail"]
