"""Until when a memory is something to act on (#651)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from sentient.agent.prompt import build_system_prompt
from sentient.app import SentientApp
from sentient.gateway.app import create_app
from sentient.memory import act_until
from tests.conftest import FakeProvider
from tests.memory.helpers import add_fact

TZ = ZoneInfo("Asia/Kolkata")
NOW = datetime(2027, 1, 4, 10, 0, tzinfo=TZ)  # a Monday


@pytest.mark.parametrize(("text", "ask"), [
    ("Dad's flight lands at 6 pm on Friday.", True),
    ("Maya has a call in 3 days.", True),
    ("Maya renews her passport before 20 February 2027.", True),
    ("Riya's birthday party is on Saturday.", True),
    ("Maya has an interview in two weeks.", False),  # no exact day
    ("Maya has a call in a few days.", False),
    ("Maya goes swimming every Tuesday.", False),
    ("Maya goes swimming on Tuesdays.", False),
    ("Maya's birthday is on 3 March.", False),
    ("Maya's sister lives in Pune.", False),
])
def test_only_a_memory_that_names_a_day_is_asked_about(text, ask):
    assert act_until.worth_asking(text) is ask


@pytest.mark.parametrize(("text", "kind", "day", "want"), [
    ("Dad's flight lands at 6 pm on Friday.", "event", "2027-01-08", "2027-01-08 18:00"),
    ("The party on Saturday is from 5 pm to 9:30 pm.", "event", "2027-01-09", "2027-01-09 21:30"),
    ("Maya sends the report by Thursday.", "deadline", "2027-01-07", "2027-01-07 23:59"),
    ("The visit is from 9 January to 15 January.", "event", "2027-01-09", "2027-01-15 23:59"),  # the last day
    ("The trip is from 28 December to 3 January.", "event", "2027-12-28", "2028-01-03 23:59"),
    ("The exam is on 05/03/2027.", "event", "2027-03-05", "2027-03-05 23:59"),
    ("Maya starts a job on 12 January.", "start", "2027-01-12", None),
    ("Dad's flight lands at 6 pm on Friday.", "event", "2027-01-20", None),  # a day the words don't name
    ("Dad's flight landed at 9 am today.", "event", "2027-01-04", None),  # over already
    ("Dad's flight lands on Friday.", "event", None, None),
    ("Dad's flight lands on Friday.", "event", "soon", None),
])
def test_the_day_is_checked_and_the_time_is_read(text, kind, day, want):
    got = act_until.parse_answer({"kind": kind, "day": day}, text, NOW.astimezone(UTC), TZ)
    assert (datetime.fromisoformat(got).astimezone(TZ).strftime("%Y-%m-%d %H:%M") if got else None) == want


def test_what_isnt_an_answer():
    assert all(act_until.parse_answer(x, "on Friday", NOW, TZ) is None for x in (None, [], "event", {}, {"kind": None}))


def _end(hours: float) -> str:
    return (datetime.now(UTC) + timedelta(hours=hours)).isoformat()


async def test_saving_one_notes_the_time_and_keeps_it_long_enough(app):
    day = (datetime.now(app.memory._tz()) + timedelta(days=5)).date()
    app.llm.json_replies = [
        {"action": "ADD", "fact_id": None, "content": None, "analysis": {
            "topics": ["Goals & Challenges"], "memory_type": "short-term", "duration": "1 day"}},
        {"kind": "event", "day": day.isoformat()},
    ]
    result = await app.memory.remember(f"Dad's flight lands at 6 pm on {day:%A}.")
    fact = await app.memory.get_fact(result["id"])
    until = datetime.fromisoformat(fact["act_until"])
    assert until.astimezone(app.memory._tz()).strftime("%Y-%m-%d %H:%M") == f"{day} 18:00"
    assert datetime.fromisoformat(fact["expires_at"]) == until + timedelta(days=1)


async def test_a_memory_without_a_day_costs_no_question(app):
    await app.memory.remember("Maya's sister Riya lives in Pune.")
    assert not [c for c in app.llm.calls if "what kind of thing it is" in c["messages"][0]["content"]]


async def test_what_is_over_is_recalled_in_chats_and_never_acted_on(app):
    mem = app.memory
    over, ahead, lasting = [await add_fact(mem, f"Dad's flight {w} lands in Pune.") for w in ("AI101", "AI202", "AI303")]
    await mem.set_act_until(over, _end(-1))
    await mem.set_act_until(ahead, _end(5))
    ids = lambda facts: {f["id"] for f in facts}  # noqa: E731
    assert ids(await mem.recall("Dad's flight", min_similarity=0)) == {over, ahead, lasting}
    assert ids(await mem.recall("Dad's flight", min_similarity=0, for_action=True)) == {ahead, lasting}
    assert ids(await mem.over_soon()) == {ahead}
    context = await app.proactivity.gather_context("gmail", "new", {}, {"q": "Dad's flight"}, include_live=False)
    said = " ".join(context["universal_search_results"]["q"]["memories"])
    assert "AI101" not in said and "AI202 lands in Pune. (only until " in said and "AI303 lands in Pune." in said


async def test_a_short_term_memory_that_is_over_is_no_reason_to_check_in(app):
    fid = await add_fact(app.memory, "Dad's flight lands.", memory_type="short-term")
    await app.memory.store.execute("UPDATE facts SET expires_at = ? WHERE id = ?", (_end(3), fid))
    assert [f["id"] for f in await app.memory.expiring_soon()] == [fid]
    await app.memory.store.execute("UPDATE facts SET act_until = ? WHERE id = ?", (_end(-1), fid))
    assert await app.memory.expiring_soon() == []


def test_the_prompt_says_when_it_is_over():
    def prompt(until):
        return build_system_prompt(snapshot={}, facts=[{"id": 7, "content": "The flight lands.", "act_until": until}],
                                   skills_index="", assistant_name="S", user_name="Maya", channel="desktop", tz=TZ)

    assert "- The flight lands. (id 7)" in prompt(None)
    assert "- The flight lands. (over since Thursday 1 January 2026, 18:00: don't act on it) (id 7)" in prompt("2026-01-01T12:30:00+00:00")
    assert "(only until Friday 1 January 2100) (id 7)" in prompt("2100-01-01T18:29:00+00:00")  # 23:59: no time was named


async def test_new_words_get_a_new_time_and_the_users_own_wins(app):
    fid = await add_fact(app.memory, "The flight lands on Friday.")
    await app.memory.set_act_until(fid, _end(5))
    fact = await app.memory.update_content(fid, "Dad lives in Pune.")
    assert fact["act_until"] is None
    await app.memory.set_act_until(fid, "2099-01-01T09:00")  # the user's timezone
    mine = (await app.memory.get_fact(fid))["act_until"]
    await app.memory._write_end(fid, _end(1), "content = ? AND act_until IS NULL", ["Dad lives in Pune."])  # a slow model
    assert (await app.memory.get_fact(fid))["act_until"] == mine
    assert (await app.memory.set_act_until(fid, None))["act_until"] is None


async def test_files_and_imports_get_none(app):
    for source in ("file:trip.pdf", "import:chatgpt"):
        fid = await add_fact(app.memory, "The flight lands on Friday.", source=source)
        await app.memory._note_end(fid)
    assert not app.llm.calls


async def test_a_merge_keeps_the_later_time(app):
    a, b = await add_fact(app.memory, "The flight lands on Friday."), await add_fact(app.memory, "Dad lands on Friday.")
    late = _end(9)
    await app.memory.set_act_until(a, _end(5))
    await app.memory.set_act_until(b, late)
    assert (await app.memory.merge_facts(a, "Dad's flight lands on Friday.", [b]))["act_until"] == late


def test_the_route(config, isolated_home, monkeypatch):
    monkeypatch.setenv("SENTIENT_GATEWAY_TOKEN", "t")
    config.assistant.timezone = "Asia/Kolkata"
    core = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "r.db", enable_background=False)
    with TestClient(create_app(core)) as client:
        client.headers["Authorization"] = "Bearer t"
        fid = client.post("/api/memories", json={"content": "Maya's sister lives in Pune."}).json()["id"]
        url = f"/api/memories/{fid}"
        assert client.get(url).json()["act_until"] is None
        assert client.patch(url, json={"act_until": "2027-01-08T18:00"}).json()["act_until"] == "2027-01-08T12:30:00+00:00"
        assert client.patch(url, json={"act_until": "soon"}).status_code == 400
        assert client.patch(url, json={"act_until": None}).json()["act_until"] is None
        assert client.patch("/api/memories/999", json={"act_until": None}).status_code == 404
