"""Offer to connect the app a message needs (#668)."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from sentient.agent import connect_offer
from sentient.app import SentientApp
from sentient.gateway.app import create_app
from tests.conftest import FakeProvider

CAL, MAIL, HOME = ["gcalendar"], ["gmail", "email_imap"], ["home_assistant"]


@pytest.fixture
async def app(config, isolated_home):
    s = SentientApp(config, llm=FakeProvider(replies=["Your calendar isn't connected yet."] * 9),
                    db_path=isolated_home / "offer.db", enable_background=False)
    await s.start()
    yield s
    await s.stop()


@pytest.mark.parametrize(("text", "want"), [
    ("What's on my calendar tomorrow?", CAL),
    ("Do I have any meetings on Friday?", CAL),
    ("Am I free tomorrow at 5?", CAL),
    ("what's on tomorrow?", CAL),
    ("Schedule a call with Priya for Monday", CAL),
    ("Move my dentist appointment to next week", CAL),
    ("Did anyone email me about the invoice?", MAIL),
    ("Any new emails?", MAIL),
    ("Summarise my inbox", MAIL),
    ("Email Priya that I'm running late", MAIL),
    ("Send an email to my landlord about the leak", MAIL),
    ("Turn off the living room lights", HOME),
    ("switch the fan on", HOME),
    ("Add milk to my Trello board", ["trello"]),
    ("Find the launch plan in Notion", ["notion"]),
    ("Search my email in Gmail for the ticket", ["gmail"]),  # the one they named
    ("Check my email in Gmail and my calendar", ["gmail", *CAL]),  # the named one settles only its own need
    ("What's the next meeting on my calendar?", CAL),
    ("What is the address in my email from Dad?", MAIL),
    ("¿Qué hay en mi calendario mañana?", CAL),
    ("Was steht morgen in meinem Kalender?", CAL),
    ("कल मेरे कैलेंडर में क्या है?", CAL),
    # about the thing, not about theirs
    ("What is a calendar?", []),
    ("What is the calendar?", []),
    ("What is Trello?", []),
    ("How do I add a card in Trello?", []),
    ("How can I turn off the lights when nobody is home?", []),
    ("What's an email address made of?", []),
    ("Which is better, Notion or Obsidian?", []),
    ("What's the next leap year?", []),
    ("What is on the moon?", []),
    ("Write a poem about light and a fan", []),
    ("Explain how email works", []),
    ("Remind me to call mum tomorrow", []),
    ("I moved my desk next to the window", []),
    ("Tell me a joke", []),
    ("", []),
    ("She checked her email. " * 30 + "What does my calendar mean here?", []),  # a pasted text
])
async def test_what_a_message_needs(app, text, want):
    assert await app.connect_offers.find(text) == want


async def test_nothing_that_is_there_already_or_forbidden(app, monkeypatch):
    async def connected():
        return {"gmail", "mcp_planner"}

    monkeypatch.setattr(app.integrations, "connected_plugins", connected)
    assert await app.connect_offers.find("Any new emails?") == []  # one of the two is enough
    assert await app.connect_offers.find("What's on my calendar tomorrow?") == CAL
    catalog = app.registry.catalog(include_hidden=True)
    server = {"id": "mcp_planner", "display_name": "planner", "description": "Your calendar.", "category": "utilities",
              "selection_hint": "", "tools": [{"name": "mcp_planner_list"}]}
    asked = "What's on my calendar tomorrow?"
    assert connect_offer.needed(asked, [*catalog, server], {"mcp_planner"}) == []  # a server does it
    ruled_out = [{**p, "tools": []} if p["id"] == "gcalendar" else p for p in catalog]
    assert connect_offer.needed(asked, ruled_out, set()) == []


async def ask(app, sid, text, channel="desktop"):
    return [e async for e in app.agent.run_turn(sid, text, channel=channel)]


async def test_the_model_is_told_and_the_chat_gets_one_card(app):
    sid = await app.store.create_session(channel="desktop")
    await ask(app, sid, "What's on my calendar tomorrow?")
    system = app.llm.calls[0]["messages"][0]["content"]
    assert "needs Google Calendar" in system and "with the button below" in system and "write no link" in system
    assert [(a["id"], a["connected"]) for a in await app.connect_offers.current(sid)] == [("gcalendar", False)]

    await ask(app, sid, "And what's on my calendar on Friday?")  # no second card, and the note doesn't promise one
    told = app.llm.calls[-1]["messages"]
    assert "under Integrations" in told[0]["content"] and "button" not in told[0]["content"].split("isn't connected yet")[1][:600]
    assert not any("connect_offer" in str(m) for m in told[1:])  # the row never reaches a model
    assert await app.connect_offers.current(sid) == []


async def test_other_places_get_the_words_and_no_card(app):
    sid = await app.store.create_session(channel="telegram")
    await ask(app, sid, "Any new emails?", channel="telegram")
    assert "needs Gmail or Email (IMAP)" in app.llm.calls[0]["messages"][0]["content"]
    assert await app.connect_offers.current(sid) == []
    sid = await app.store.create_session(channel="mcp")
    await ask(app, sid, "Any new emails?", channel="mcp")  # another app's words
    assert "isn't connected yet" not in app.llm.calls[-1]["messages"][0]["content"]


async def test_two_apps_turned_down_at_once_are_both_kept(app):
    await asyncio.gather(*(app.connect_offers.forget(i) for i in MAIL))
    assert await app.connect_offers.never() == sorted(MAIL)


def test_routes(config, isolated_home, monkeypatch):
    monkeypatch.setenv("SENTIENT_GATEWAY_TOKEN", "test-token")
    core = SentientApp(config, llm=FakeProvider(replies=["Not connected yet."] * 3), db_path=isolated_home / "r.db", enable_background=False)
    with TestClient(create_app(core)) as c:
        c.headers.update({"Authorization": "Bearer test-token"})

        def offered():
            sid = c.post("/api/sessions").json()["session_id"]
            c.post("/api/chat", json={"text": "What's on my calendar tomorrow?", "session_id": sid})
            return sid, c.get(f"/api/sessions/{sid}/connect-offer").json()

        sid, [app] = offered()
        assert app == {"id": "gcalendar", "display_name": "Google Calendar", "icon": app["icon"], "connected": False,
                       "need": "calendar"}
        assert c.post("/api/integrations/nothing/never-offer").status_code == 404
        assert c.post("/api/integrations/gcalendar/never-offer").json() == {"ok": True}
        assert c.get(f"/api/sessions/{sid}/connect-offer").json() == []
        assert offered()[1] == []


async def test_two_things_needed_are_told_as_two(app):
    await ask(app, await app.store.create_session(channel="desktop"), "Check my calendar and my email for tomorrow")
    system = app.llm.calls[0]["messages"][0]["content"]
    assert "Google Calendar and Gmail or Email (IMAP) aren't connected yet" in system and "connect them" in system
