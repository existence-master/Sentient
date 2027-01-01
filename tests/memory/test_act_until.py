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
    # a number is a day only where it is written as one
    ("Dad's flight lands at 6 pm on Friday.", "event", "2027-01-06", None),
    ("Dinner for 6 people on Friday.", "event", "2027-01-06", None),
    ("The visit lasts until the 11th.", "event", "2027-01-11", "2027-01-11 23:59"),
    ("The course runs 9 to 15 January.", "event", "2027-01-15", "2027-01-15 23:59"),
    ("The course runs January 9-15.", "event", "2027-01-09", "2027-01-15 23:59"),
    ("The fair is from Friday to Sunday.", "event", "2027-01-08", "2027-01-10 23:59"),
    ("The fair is from 5 pm Friday to 9 pm Sunday.", "event", "2027-01-08", "2027-01-10 21:00"),
    # another date in the note is not the end of this one
    ("Maya must submit the report by 9 January before the conference on 15 January.", "deadline", "2027-01-09", "2027-01-09 23:59"),
    # "in 3 days" is one day, whatever the model counted
    ("Maya has a call in 3 days.", "event", "2027-01-07", "2027-01-07 23:59"),
    ("Maya has a call in 3 days.", "event", "2027-01-08", "2027-01-07 23:59"),
    ("Maya has a call in a few days.", "event", "2027-01-08", None),
    # each time belongs to the day next to it
    ("The flight departs at 11 pm on 8 January and lands at 6 am on 9 January.", "event", "2027-01-09", "2027-01-09 06:00"),
    ("The flight departs on 8 January at 11 pm and lands on 9 January at 6 am.", "event", "2027-01-09", "2027-01-09 06:00"),
    ("The flight leaves on Friday at 11 pm, arriving Saturday.", "event", "2027-01-09", "2027-01-09 23:59"),
    ("The party on Saturday is from 9 pm to 1 am.", "event", "2027-01-09", "2027-01-10 01:00"),
    ("The party is on Friday from 11 pm to 1 am Saturday.", "event", "2027-01-09", "2027-01-09 01:00"),
    ("The party is on Friday from 11 pm to 1 am Saturday.", "event", "2027-01-08", "2027-01-09 01:00"),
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
    assert mine is not None


@pytest.mark.parametrize("value", ["2099-01-01T09:00", None])
async def test_what_the_user_says_while_the_model_thinks_wins(app, monkeypatch, value):
    """Also "no end", which leaves the field as empty as it was."""
    fid = await add_fact(app.memory, "The flight lands on Friday.")
    day = datetime.now(app.memory._tz()).date()
    day += timedelta(days=(4 - day.weekday()) % 7)

    async def slow(role, messages, **kw):
        await app.memory.set_act_until(fid, value)
        return {"kind": "event", "day": day.isoformat()}

    monkeypatch.setattr(app.llm, "complete_json", slow)
    await app.memory._note_end(fid)
    got = (await app.memory.get_fact(fid))["act_until"]
    assert (got is None) if value is None else got.startswith("2099")


async def test_a_time_cleared_on_a_replaced_memory_stays_cleared(app, monkeypatch):
    """Its ``updated_at`` stands still, so the late answer can't see that the user cleared it."""
    fid = await add_fact(app.memory, "The flight lands on Friday.")
    await app.store.execute("UPDATE facts SET state = 'superseded' WHERE id = ?", (fid,))
    day = datetime.now(app.memory._tz()).date()
    day += timedelta(days=(4 - day.weekday()) % 7)

    async def slow(role, messages, **kw):
        await app.memory.set_act_until(fid, None)
        return {"kind": "event", "day": day.isoformat()}

    monkeypatch.setattr(app.llm, "complete_json", slow)
    await app.memory._note_end(fid)
    assert (await app.memory.get_fact(fid))["act_until"] is None


async def test_new_words_given_on_approval_get_no_answer_about_the_old_ones(app, monkeypatch):
    fid = await add_fact(app.memory, "The flight lands on Friday.")
    day = datetime.now(app.memory._tz()).date()
    day += timedelta(days=(4 - day.weekday()) % 7)

    async def slow(role, messages, **kw):  # what approve writes first, before its new updated_at
        await app.store.execute("UPDATE facts SET content = 'Dad lives in Pune.', act_until = NULL WHERE id = ?", (fid,))
        return {"kind": "event", "day": day.isoformat()}

    monkeypatch.setattr(app.llm, "complete_json", slow)
    await app.memory._note_end(fid)
    assert (await app.memory.get_fact(fid))["act_until"] is None


async def test_a_merge_sees_that_a_time_came_in(app, monkeypatch):
    a, b = await add_fact(app.memory, "The flight lands on Friday."), await add_fact(app.memory, "Dad lands on Friday.")
    embed = app.memory._embed

    async def slow(texts):
        await app.memory._write_end(a, _end(9), "act_until IS NULL", [])
        return await embed(texts)

    monkeypatch.setattr(app.memory, "_embed", slow)
    assert await app.memory.merge_facts(a, "Dad's flight lands on Friday.", [b]) is None  # another night
    assert (await app.memory.get_fact(a))["act_until"] is not None


async def test_what_is_over_leaves_memory_md_without_a_new_memory(app):
    fid = await add_fact(app.memory, "Dad's flight AI101 lands in Pune on Friday.")
    await app.memory.set_act_until(fid, _end(2))
    await app.evolution.update_profile(force=True)
    app.workspace.write("memory", "# Long-term memory\n\n- Dad's flight AI101 lands in Pune on Friday.\n- Maya likes tea.\n")
    asked = len(app.llm.text_calls)
    await app.evolution.update_profile(datetime.now(UTC) + timedelta(hours=3), force=True)
    assert app.workspace.memory.read_text(encoding="utf-8") == "# Long-term memory\n\n- Maya likes tea.\n"
    assert len(app.llm.text_calls) == asked  # in code


async def test_a_memory_that_was_over_before_keeps_no_line(app):
    """Two with the same words and another time: neither keeps the line once both are over."""
    said = "Dad's flight AI101 lands in Pune on Friday."
    a, b = await add_fact(app.memory, said), await add_fact(app.memory, said + " ")
    await app.memory.set_act_until(a, _end(1))
    await app.memory.set_act_until(b, _end(5))
    now = datetime.now(UTC)
    first = await app.memory.over_since(now.isoformat(), (now + timedelta(hours=2)).isoformat())
    assert not first(said)  # the other one is still to come
    second = await app.memory.over_since((now + timedelta(hours=2)).isoformat(), (now + timedelta(hours=6)).isoformat())
    assert second(said)


async def test_a_time_set_to_before_the_last_cleanup_is_cleaned_up_too(app):
    said = "Dad's flight AI101 lands in Pune on Friday."
    fid = await add_fact(app.memory, said)
    cleaned = datetime.now(UTC)
    later = (cleaned + timedelta(hours=1)).isoformat()
    assert await app.memory.over_since(cleaned.isoformat(), later) is None
    await app.memory.set_act_until(fid, (cleaned - timedelta(days=2)).isoformat())
    assert (await app.memory.over_since(cleaned.isoformat(), later))(said)
    changed = (await app.store.fetchone("SELECT updated_at FROM facts WHERE id = ?", (fid,)))["updated_at"]
    assert await app.memory.over_since(changed, later)  # changed in the very moment of the cleanup
    assert await app.memory.over_since(later, (cleaned + timedelta(hours=2)).isoformat()) is None  # only once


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
