"""A question an MCP server asks in the middle of a tool call reaches the user (#579), on both protocols."""

import asyncio
import copy
import json
import sys
from pathlib import Path

import pytest

from sentient.app import SentientApp
from sentient.integrations import mcp_ask
from sentient.integrations.mcp_ask import BadAnswer, NotAskable, checked_answer, form_fields
from sentient.tools.base import Risk
from tests.conftest import FakeProvider, tool_call

SERVER = Path(__file__).with_name("mcp_asking_server.py")


@pytest.fixture(params=["old", "new"])
async def app(request, config, isolated_home, keychain):
    config.integrations.mcp_servers = {
        "Tables": {"transport": "stdio", "command": sys.executable, "args": [str(SERVER), request.param], "enabled": True}}
    app = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "ask.db", enable_background=False)
    await app.start()
    try:
        for _ in range(300):
            if app.integrations.mcp.list()[0]["status"] == "connected":
                break
            await asyncio.sleep(0.1)
        else:
            raise AssertionError(app.integrations.mcp.list()[0])
        yield app
    finally:
        await app.stop()


async def _chat(app, answer, *, tool="mcp_tables_book", channel="desktop"):
    """One chat turn that calls the tool. ``answer(question)`` runs when the form shows."""
    app.config.tools.approvals.mode = "off"
    app.llm.replies = [[tool_call(tool, day="Friday")], "Done."]
    session = await app.store.create_session()
    questions, result = [], None
    async for ev in app.agent.run_turn(session, "Book a table for Friday", channel=channel):
        if ev.type == "tool_progress" and ev.kind == "question":
            questions.append(ev.data)
            if ev.data["status"] == "waiting":
                await answer(ev.data)
        if ev.type == "tool_result":
            result = ev.result
    return questions, result


async def test_the_question_is_shown_and_the_answer_goes_to_the_server(app):
    asked = app.integrations.mcp.questions

    async def answer(q):
        with pytest.raises(BadAnswer, match="Seating"):
            asked.answer(q["question_id"], "accept", {"note": "window"})
        assert asked.answer(q["question_id"], "accept", {"seating": "terrace", "note": "", "other": "x"})
        assert not asked.answer(q["question_id"], "accept", {"seating": "inside"})  # only the first answer counts

    (shown, ended), result = await _chat(app, answer)
    assert shown["server"] == "Tables" and shown["message"] == "Two areas are free. Which one?"
    assert shown["fields"] == [
        {"name": "seating", "label": "Seating", "help": "Where would you like to sit?", "required": True, "kind": "choice",
         "options": [{"value": "inside", "label": "Inside"}, {"value": "terrace", "label": "Terrace"}]},
        {"name": "note", "label": "Note for the restaurant", "help": "", "required": False, "kind": "text"}]
    assert ended == {"question_id": shown["question_id"], "status": "answered"}
    assert json.loads(result["content"]) == {"action": "accept", "answer": {"seating": "terrace"}}
    assert "unanswered_question" not in result


async def test_no_thanks(app):
    async def answer(q):
        assert app.integrations.mcp.questions.answer(q["question_id"], "decline")

    (_, ended), result = await _chat(app, answer)
    assert ended["status"] == "declined" and json.loads(result["content"])["action"] == "decline"


@pytest.mark.parametrize("status", ["declined", "expired"])
async def test_a_server_that_fails_without_an_answer(app, monkeypatch, status):
    """Not answering is the user's choice, so it never reads as a fault of the server."""
    monkeypatch.setattr(mcp_ask, "ANSWER_S", 0.2 if status == "expired" else 30)

    async def answer(q):
        if status == "declined":
            app.integrations.mcp.questions.answer(q["question_id"], "decline")

    (_, ended), result = await _chat(app, answer, tool="mcp_tables_strict")
    assert ended["status"] == status and result.get("declined", False) is (status == "declined")
    assert result["error"].startswith("NOT DONE. ") and "Two areas are free. Which one?" in result["error"]
    assert "elicitation was decline" in result["error"]


async def test_the_route(app):
    from httpx import ASGITransport, AsyncClient

    from sentient.gateway.app import create_app

    gateway = create_app(app)
    gateway.state.token, gateway.state.sentient = "t", app  # the app runs already, so the gateway's own start isn't needed
    async with AsyncClient(transport=ASGITransport(gateway), base_url="http://127.0.0.1",
                           headers={"Authorization": "Bearer t"}) as web:
        async def send(**body):
            return await web.post("/api/questions", json=body)

        async def answer(q):
            mine = {"question_id": q["question_id"], "action": "accept"}
            wrong = await send(**mine, content={"seating": "roof"})
            assert wrong.status_code == 422 and "Seating" in wrong.json()["detail"]
            done = await send(**mine, content={"seating": "inside"})
            assert (done.status_code, done.json()) == (200, {"done": True})
            assert (await send(**mine, content={"seating": "inside"})).status_code == 404

        _, result = await _chat(app, answer)
        assert json.loads(result["content"])["answer"] == {"seating": "inside"}
        assert (await send(question_id="nope", action="decline")).status_code == 404
        assert (await send(question_id="nope", action="maybe")).status_code == 422


async def test_nobody_answers(app, monkeypatch):
    monkeypatch.setattr(mcp_ask, "ANSWER_S", 0.2)

    async def answer(q):
        pass

    (_, ended), result = await _chat(app, answer)
    assert ended["status"] == "expired" and json.loads(result["content"])["action"] == "cancel"


async def test_the_time_to_answer_is_not_the_servers_time(app, monkeypatch):
    app.config.integrations.mcp_timeout_s = 1

    async def answer(q):
        asyncio.get_running_loop().call_later(
            2, app.integrations.mcp.questions.answer, q["question_id"], "accept", {"seating": "inside"})

    _, result = await _chat(app, answer)
    assert json.loads(result["content"])["answer"] == {"seating": "inside"}


async def test_a_run_nobody_watches_gets_the_question_in_words(app):
    ctx = app.agent.tool_context(None, "task")
    result = await app.registry.get("mcp_tables_book").call(ctx, {"day": "Friday"})
    assert json.loads(result["content"])["action"] == "cancel"
    assert "Where would you like to sit? (Inside, Terrace)" in result["unanswered_question"]
    assert "Never answer for them" in result["unanswered_question"]
    questions, _ = await _chat(app, None, channel="telegram")
    assert questions == []


async def test_a_password_is_never_asked_for(app):
    questions, result = await _chat(app, None, tool="mcp_tables_login")
    assert questions == [] and json.loads(result["content"])["action"] == "cancel"
    assert "password, code or card number" in result["unanswered_question"]


async def test_stopping_the_reply_forgets_the_question(app):
    app.config.tools.approvals.mode = "off"
    app.llm.replies = [[tool_call("mcp_tables_book", day="Friday")], "Done."]
    turn = app.agent.run_turn(await app.store.create_session(), "Book a table", channel="desktop")
    async for ev in turn:
        if ev.type == "tool_progress" and ev.kind == "question":
            question = ev.data["question_id"]
            break
    await turn.aclose()
    await asyncio.sleep(0.1)
    assert not app.integrations.mcp.questions.answer(question, "accept", {"seating": "inside"})
    assert app.integrations.mcp.servers["Tables"].calls == []


async def test_a_question_from_an_apps_page_is_not_shown_in_the_chat(app):
    """A page's own look-up asks while the chat's call runs: the chat must not get the page's question."""
    mcp = app.integrations.mcp
    conn = mcp.servers["Tables"]
    look_up = copy.copy(app.registry.get("mcp_tables_book"))
    look_up.risk, look_up.risk_fn = Risk.read, None
    page = []

    async def answer(q):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mcp, "_app_conn", lambda name: conn)
            mp.setitem(conn.app_tools, "book", look_up)
            page.append(await asyncio.wait_for(mcp.app_call("mcp_tables_book", "book", {"day": "Monday"}), 20))
        assert mcp.questions.answer(q["question_id"], "accept", {"seating": "inside"})

    questions, result = await _chat(app, answer)
    assert [q["status"] for q in questions] == ["waiting", "answered"]
    assert '"cancel"' in json.dumps(page[0]).replace("\\", "")
    assert json.loads(result["content"])["answer"] == {"seating": "inside"} and conn.calls == []


def test_fields_of_every_kind():
    fields = form_fields({"properties": {
        "when": {"type": "string", "format": "date"}, "people": {"type": "integer", "minimum": 1, "maximum": 8, "default": 2},
        "quiet": {"type": "boolean", "default": "maybe"}, "price": {"type": "number"},
        "extras": {"type": "array", "maxItems": 1, "items": {"anyOf": [{"const": "cake", "title": "Cake"}, {"const": "wine"}]}},
    }, "required": ["when", "quiet"]})
    assert [f["kind"] for f in fields] == ["text", "integer", "boolean", "number", "choices"]
    assert fields[0]["format"] == "date" and fields[1]["default"] == 2 and "default" not in fields[2]
    good = {"when": "2027-02-01", "people": 3, "quiet": False, "extras": ["wine"]}
    assert checked_answer(fields, {**good, "price": None}) == good
    for bad in ({"when": ""}, {"people": 9}, {"people": 1.5}, {"people": True}, {"quiet": "no"}, {"extras": ["cake", "wine"]},
                {"extras": ["beer"]}, {"price": float("inf")}, {"price": float("nan")}, {"price": 10**309}, {"people": -(10**309)},
                {"extras": [{}]}):
        with pytest.raises(BadAnswer):
            checked_answer(fields, {**good, **bad})


def test_odd_values_are_an_answer_problem_not_a_crash():
    fields = form_fields({"properties": {
        "seating": {"type": "string", "enum": ["inside", "terrace"], "default": ["inside"]},
        "people": {"type": "integer", "maximum": 10**400, "default": 10**309}}})
    assert all("default" not in f and "max" not in f for f in fields)
    for bad in ({}, ["inside"], 3):
        with pytest.raises(BadAnswer, match="Pick one"):
            checked_answer(fields, {"seating": bad or {"a": 1}})


@pytest.mark.parametrize("name, spec, message", [
    ("apiKey", {"type": "string"}, ""), ("code", {"type": "string", "title": "Verification code"}, ""),
    ("value", {"type": "string"}, "What is your password?"), ("x", {"type": "string", "description": "Card number"}, ""),
    ("place", {"type": "object"}, ""), ("value", {"type": "integer"}, "What is your verification code?"),
    ("value", {"type": "number"}, "Type your PIN code"),
    ("people", {"type": "integer", "minimum": 10**20}, ""), ("people", {"type": "number", "maximum": -(10**400)}, ""),
    ("note", {"type": "string", "minLength": 10**9}, ""), ("note", {"type": "string", "maxLength": -(10**20)}, ""),
])
def test_forms_that_are_not_shown(name, spec, message):
    with pytest.raises(NotAskable):
        form_fields({"properties": {name: spec}}, message)


def test_ordinary_words_are_fine():
    assert form_fields({"properties": {"pin": {"type": "boolean", "title": "Pin it to the top?"}}}) != []
    assert form_fields({"properties": {"ok": {"type": "boolean"}}}, "Your password was reset. Go on?") != []
    assert form_fields({"properties": {"zip": {"type": "string", "title": "Postal code"}}}) != []
