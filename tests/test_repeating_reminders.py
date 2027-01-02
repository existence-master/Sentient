"""Repeating reminders and alarms (#706): "remind me every day at 8 am to take my pills".

They go off without a model, and each time saves the next one first, so neither a crash nor a failed notification can
end them quietly.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from sentient.agent.fastpath import en
from sentient.app import SentientApp
from sentient.gateway.app import create_app
from sentient.llm.events import ToolCallEvent
from sentient.reminders.repeat import RepeatError, latest_until, next_after, read
from sentient.tools.rules import OUTSIDE_KEY
from tests.conftest import FakeProvider
from tests.test_quick_commands import _app, _reply, _turn

IST = ZoneInfo("Asia/Kolkata")
BERLIN = ZoneInfo("Europe/Berlin")
NOW = datetime(2027, 1, 2, 13, 0, tzinfo=IST)  # a Saturday

SAID = [  # what is said, set_reminder's words, what about, and what Sentient answers
    ("Remind me to take my pills every day at 8 am and 8 pm.", "daily", "08:00,20:00", "take my pills",
     "every day at 8:00 AM and 8:00 PM"),
    ("remind me every day at 8 am to take my pills", "daily", "08:00", "take my pills", "every day at 8:00 AM"),
    ("remind me at 8 am, 2 pm and 8 pm every day to take my drops", "daily", "08:00,14:00,20:00", "take my drops",
     "every day at 8:00 AM, 2:00 PM and 8:00 PM"),
    ("remind me at 9 am every weekday to stand up", "weekdays", "09:00", "stand up", "every weekday at 9:00 AM"),
    ("remind me every Monday, Wednesday and Friday at 6:30 pm to run", "monday,wednesday,friday", "18:30", "run",
     "every Monday, Wednesday and Friday at 6:30 PM"),
    ("remind me to put the bins out on Tuesdays at 7 pm", "tuesday", "19:00", "put the bins out",
     "every Tuesday at 7:00 PM"),
    ("remind me on the 1st of every month at 9 am to pay rent", "monthly", "2027-02-01 09:00", "pay rent",
     "on the 1st of every month at 9:00 AM"),
    ("remind me to pay rent every month on the 22nd at 9 am", "monthly", "2027-01-22 09:00", "pay rent",
     "on the 22nd of every month at 9:00 AM"),
    ("remind me every year on 14 March at 9 am to call mom", "yearly", "2027-03-14 09:00", "call mom",
     "every year on 14 March at 9:00 AM"),
    ("remind me every night at 10 to lock the door", "daily", "22:00", "lock the door", "every day at 10:00 PM"),
    ("remind me to stretch daily at 3 pm", "daily", "15:00", "stretch", "every day at 3:00 PM"),
]
ALARMS = [
    ("wake me at 7 every weekday", "weekdays", "07:00", "", "Alarm set for every weekday at 7:00 AM."),
    ("wake me up every day at 6:30", "daily", "06:30", "", "Alarm set for every day at 6:30 AM."),
    ("set an alarm for 7 on weekdays called gym", "weekdays", "07:00", "gym", "Gym alarm set for every weekday at 7:00 AM."),
    ("set an alarm every saturday at 9 am", "saturday", "09:00", "", "Alarm set for every Saturday at 9:00 AM."),
]
LEFT_TO_THE_MODEL = [
    "remind me every day to drink water",                       # no time
    "remind me every day at 8 to drink water",                  # morning or evening?
    "remind me every two hours to drink water",                 # a rhythm only a task has
    "remind me every other day at 8 am to water the plants",
    "remind me every first monday at 9 am to pay",
    "remind me every day at 8 am until Friday to take my pills",
    "remind me every weekday at 9 am except friday to stand up",
    "remind me every day at 8 am to take it",                   # only the chat knows what "it" is
    "remind me to call Ravi on Friday every day at 9 am",       # which one?
    "remind me every 31 april at 9 am to laugh",
    "every day at 8 am tell me the news",                       # work, not a reminder
    "remind me every morning at 8 what's on my calendar",
    "remind me to ask about daily limits tomorrow at 9 am",
    "set an alarm for 2 every day",                             # 2 AM or 2 PM?
]


@pytest.mark.parametrize(("text", "repeat", "at", "message", "said"), SAID)
def test_said_plainly(text, repeat, at, message, said):
    cmd = en.parse(text, NOW)
    assert cmd is not None and cmd.action == "reminder"
    assert (cmd.repeat, cmd.times, cmd.message) == (repeat, at, message)
    assert en.repeat_text(read(cmd.repeat, cmd.times, NOW)[0]) == said


@pytest.mark.parametrize(("text", "repeat", "at", "label", "said"), ALARMS)
def test_alarms_said_plainly(text, repeat, at, label, said):
    cmd = en.parse(text, NOW)
    assert cmd is not None and cmd.action == "alarm" and (cmd.repeat, cmd.times, cmd.label) == (repeat, at, label)
    assert en.alarm_set({"kind": "alarm", "label": label, "repeat": read(repeat, at, NOW)[0]}, NOW) == said


@pytest.mark.parametrize("text", LEFT_TO_THE_MODEL)
def test_anything_unclear_goes_to_the_model(text):
    assert en.parse(text, NOW) is None


def test_a_word_about_repeating_inside_a_plain_reminder_is_left_alone():
    cmd = en.parse("remind me at 8 pm to check the everyday list", NOW)
    assert cmd is not None and not cmd.repeat and cmd.message == "check the everyday list"


# ---------------------------------------------------------------------------- the rules
def _dates(repeat: dict, after: datetime, n: int) -> list[str]:
    out, at = [], after
    for _ in range(n):
        at = next_after(repeat, at, after.tzinfo)
        out.append(f"{at.astimezone(after.tzinfo):%Y-%m-%d %H:%M}")
    return out


@pytest.mark.parametrize(("repeat", "at", "expected"), [
    ("daily", "08:00, 20:00", ["2027-01-02 20:00", "2027-01-03 08:00", "2027-01-03 20:00"]),
    ("every day", "2027-01-10 08:00", ["2027-01-10 08:00", "2027-01-11 08:00"]),  # not before the day given
    ("weekdays", "9:00 am", ["2027-01-04 09:00", "2027-01-05 09:00"]),
    ("weekends", "13:30", ["2027-01-02 13:30", "2027-01-03 13:30", "2027-01-09 13:30"]),
    ("Mon, Thu", "18:00", ["2027-01-04 18:00", "2027-01-07 18:00", "2027-01-11 18:00"]),
    ("weekly", "2027-01-05 18:00", ["2027-01-05 18:00", "2027-01-12 18:00"]),
    ("monthly", "2027-01-31 09:00", ["2027-01-31 09:00", "2027-02-28 09:00", "2027-03-31 09:00", "2027-04-30 09:00"]),
    ("on the 3rd of every month at 9:00 AM", "2027-01-03 09:00", ["2027-01-03 09:00", "2027-02-03 09:00"]),
    ("monthly on the 15th", "09:00", ["2027-01-15 09:00", "2027-02-15 09:00"]),
    ("yearly", "2028-02-29 09:00", ["2028-02-29 09:00", "2029-02-28 09:00"]),
])
def test_when_it_goes_off(repeat, at, expected):
    rule, first = read(repeat, at, NOW)
    got = [f"{first.astimezone(IST):%Y-%m-%d %H:%M}"]
    got += _dates(rule, first.astimezone(IST), len(expected) - 1)
    assert got == expected


@pytest.mark.parametrize(("repeat", "at"), [
    ("daily", ""), ("every 2 hours", "08:00"), ("hourly", "08:00"), ("every other day", "08:00"), ("monthly", "08:00"),
    ("daily", "soon"), ("daily", "2027-01-05"), ("monthly on monday", "2027-01-05 08:00"), ("daily", "25:00"),
    ("daily", "1:00,2:00,3:00,4:00,5:00,6:00,7:00"),
])
def test_what_it_cannot_do_is_said(repeat, at):
    with pytest.raises(RepeatError):
        read(repeat, at, NOW)


def test_eight_stays_eight_when_the_clocks_change():
    after = datetime(2027, 3, 26, 12, 0, tzinfo=BERLIN)  # the clocks go forward on 28 March at 2:00
    daily = {"every": "day", "times": ["08:00"]}
    assert _dates(daily, after, 3) == ["2027-03-27 08:00", "2027-03-28 08:00", "2027-03-29 08:00"]
    skipped = {"every": "day", "times": ["02:30"]}  # no such time that night: right after the jump, and only once
    assert _dates(skipped, after, 3) == ["2027-03-27 02:30", "2027-03-28 03:30", "2027-03-29 02:30"]
    twice = datetime(2027, 10, 30, 12, 0, tzinfo=BERLIN)  # 2:30 comes twice on the 31st
    assert _dates(skipped, twice, 2) == ["2027-10-31 02:30", "2027-11-01 02:30"]


def test_switched_off_for_a_week():
    due = datetime(2027, 1, 3, 8, 0, tzinfo=IST)
    now = datetime(2027, 1, 10, 13, 0, tzinfo=IST)
    last, following = latest_until({"every": "day", "times": ["08:00", "20:00"]}, due, now, IST)
    assert last.astimezone(IST) == datetime(2027, 1, 10, 8, 0, tzinfo=IST)
    assert following.astimezone(IST) == datetime(2027, 1, 10, 20, 0, tzinfo=IST)


# ---------------------------------------------------------------------------- in the app
async def _pills(s) -> dict:
    """Pills at 8 and 20, first due two days ago at 8 PM: the computer was off since."""
    zone = s.config.assistant.timezone = "Asia/Kolkata"
    rule, first = read("daily", "08:00, 20:00", datetime.now(ZoneInfo(zone)))
    return await s.reminders.add("reminder", first, message="take my pills", connector="to", repeat=rule)


async def test_said_done_and_listed_without_the_model(config, isolated_home):
    llm = FakeProvider()
    s = await _app(config, isolated_home, llm)
    try:
        sid = await s.store.create_session(channel="desktop")
        events = await _turn(s, sid, "Remind me to take my pills every day at 8 am and 8 pm.")
        assert llm.calls == [] and llm.text_calls == []
        assert _reply(events) == "OK, I'll remind you to take your pills every day at 8:00 AM and 8:00 PM."
        call = next(e for e in events if isinstance(e, ToolCallEvent))
        assert call.name == "set_reminder" and call.arguments["repeat"] == "daily"
        assert _reply(await _turn(s, sid, "what are my reminders")) == \
            "You have 1 reminder: to take your pills every day at 8:00 AM and 8:00 PM."
        upcoming = [i for i in (await s.timeline.upcoming())["items"] if i["kind"] == "reminders"]
        assert upcoming[0]["detail"] == "Repeats every day at 8:00 AM and 8:00 PM"
        assert upcoming[0]["undo"]["label"] == "Turn off"
        assert _reply(await _turn(s, sid, "cancel my reminder to take my pills")).startswith("Cancelled")
        assert await s.reminders.list() == []
    finally:
        await s.stop()


async def test_going_off_sets_the_next_one(config, isolated_home):
    s = await _app(config, isolated_home, FakeProvider())
    try:
        one = await _pills(s)
        first = datetime.fromisoformat(one["fire_at"])
        assert await s.reminders.fire_due(first + timedelta(seconds=1)) == 1
        assert await s.reminders.fire_due(first + timedelta(seconds=2)) == 0  # once
        [nxt] = await s.reminders.list()
        assert datetime.fromisoformat(nxt["fire_at"]) == first + timedelta(hours=12)
        assert (nxt["message"], nxt["repeat"]) == ("take my pills", one["repeat"])
        assert (await s.reminders.get(one["id"]))["status"] == "fired"
        notes = [n for n in await s.store.fetchall("SELECT * FROM notifications") if n["kind"] == "reminder"]
        assert [n["body"] for n in notes] == ["Take my pills"]
        _, cancelled = await s.reminders.cancel(nxt["id"])  # cancelling the one that waits ends it
        assert cancelled and await s.reminders.fire_due(first + timedelta(days=5)) == 0
    finally:
        await s.stop()


async def test_off_for_days_reminds_once(config, isolated_home):
    s = await _app(config, isolated_home, FakeProvider())
    try:
        one = await _pills(s)
        later = datetime.fromisoformat(one["fire_at"]) + timedelta(days=3, hours=1)
        assert await s.reminders.fire_due(later) == 1
        [nxt] = await s.reminders.list()
        assert datetime.fromisoformat(nxt["fire_at"]) > later
        notes = [n for n in await s.store.fetchall("SELECT * FROM notifications") if n["kind"] == "reminder"]
        assert len(notes) == 1 and "It was due at" in notes[0]["body"]
        fired = await s.reminders.get(one["id"])
        assert datetime.fromisoformat(fired["fire_at"]) == later - timedelta(hours=1)  # the last time, not the first
    finally:
        await s.stop()


async def test_a_notification_that_fails_keeps_it_going(config, isolated_home, monkeypatch):
    s = await _app(config, isolated_home, FakeProvider())
    try:
        one = await _pills(s)
        at = datetime.fromisoformat(one["fire_at"]) + timedelta(seconds=1)
        real = s.notify

        async def broken(*a, **k):
            raise RuntimeError("no window")

        monkeypatch.setattr(s, "notify", broken)
        assert await s.reminders.fire_due(at) == 0
        monkeypatch.setattr(s, "notify", real)
        assert await s.reminders.fire_due(at) == 1  # tried again, and the next one is there once
        assert len(await s.reminders.list()) == 1
    finally:
        await s.stop()


async def test_a_crash_right_after_saving_the_next_one(config, isolated_home):
    s = await _app(config, isolated_home, FakeProvider())
    try:
        one = await _pills(s)
        first = datetime.fromisoformat(one["fire_at"])
        assert await s.reminders._save_next(one, first + timedelta(hours=12))  # and then the power went
        assert await s.reminders.fire_due(first + timedelta(seconds=1)) == 1
        assert [datetime.fromisoformat(r["fire_at"]) for r in await s.reminders.list()] == [first + timedelta(hours=12)]
    finally:
        await s.stop()


async def test_cancelled_while_it_goes_off(config, isolated_home):
    s = await _app(config, isolated_home, FakeProvider())
    try:
        one = await _pills(s)
        await s.reminders.cancel(one["id"])
        due = datetime.fromisoformat(one["fire_at"])
        assert await s.reminders._fire(one, due, due + timedelta(seconds=1)) is False
        assert await s.reminders.list() == []  # no next one either
    finally:
        await s.stop()


async def test_a_snoozed_alarm_leaves_tomorrows_alone(config, isolated_home):
    s = await _app(config, isolated_home, FakeProvider())
    try:
        s.config.assistant.timezone = "Asia/Kolkata"
        rule, first = read("daily", "07:00", datetime.now(IST))
        alarm = await s.reminders.add("alarm", first, label="gym", repeat=rule)
        assert await s.reminders.fire_due(first + timedelta(seconds=1)) == 1
        rang, snoozed = await s.reminders.snooze(9, now=first + timedelta(seconds=20))
        assert rang["id"] == alarm["id"] and snoozed["repeat"] is None
        waiting = await s.reminders.list()
        assert [bool(r["repeat"]) for r in waiting] == [False, True]
        assert datetime.fromisoformat(waiting[1]["fire_at"]) == first + timedelta(days=1)
    finally:
        await s.stop()


async def test_the_tools(config, isolated_home):
    s = await _app(config, isolated_home, FakeProvider())
    try:
        ctx = s.agent.tool_context("x", "desktop")
        tool = {t.name: t for p in s.registry.plugins() for t in p.tools}
        res = await tool["set_reminder"].call(ctx, {"message": "take my pills", "at": "08:00, 20:00", "repeat": "daily"})
        assert res["reminder"]["repeats"] == "every day at 8:00 AM and 8:00 PM"
        assert "still_on" not in res and "replaced" not in res
        also = await tool["set_reminder"].call(
            s.agent.tool_context("y", "desktop"), {"message": "Take my pills", "at": "14:00", "repeat": "daily"})
        assert [r["when"] for r in also["still_on"]] == ["every day at 8:00 AM and 8:00 PM"] and "replaced" not in also
        once = await tool["set_reminder"].call(ctx, {"message": "call Ravi", "in_minutes": 5, "repeat": "none"})
        assert once["reminder"]["repeat"] is None
        bad = await tool["set_reminder"].call(ctx, {"message": "drink", "at": "08:00", "repeat": "every 2 hours"})
        assert "create_task_from_prompt" in bad["error"]
        alarm = await tool["set_alarm"].call(ctx, {"at": "07:00", "repeat": "weekdays"})
        assert alarm["reminder"]["repeats"] == "every weekday at 7:00 AM"
        assert alarm["reminder"]["next_time"].endswith(", 07:00")
    finally:
        await s.stop()


@pytest.mark.parametrize("words", ["take my pills", "my pills reminder", "id", "Take the pills."])
async def test_moving_one(config, isolated_home, words):
    """"Move my pills reminder to 9 and 21", said by a model in one call or in two."""
    s = await _app(config, isolated_home, FakeProvider())
    try:
        old = await _pills(s)
        rent = await s.reminders.add("reminder", datetime.now(UTC) + timedelta(days=2), message="pay rent", connector="to")
        tool = {t.name: t for p in s.registry.plugins() for t in p.tools}["set_reminder"]
        ctx = s.agent.tool_context("x", "desktop")
        which = old["id"] if words == "id" else words
        first = await tool.call(ctx, {"message": "take my pills", "at": "09:00", "repeat": "daily", "replaces": which})
        assert [r["when"] for r in first["replaced"]] == ["every day at 8:00 AM and 8:00 PM"]
        second = await tool.call(ctx, {"message": "take my pills", "at": "21:00", "repeat": "daily", "replaces": which})
        assert "replaced" not in second  # the one set a moment ago stays
        on = {(r["message"], (r["repeat"] or {}).get("times", [""])[0]) for r in await s.reminders.list()}
        assert on == {("take my pills", "09:00"), ("take my pills", "21:00"), ("pay rent", "")}
        assert (await s.reminders.get(rent["id"]))["status"] == "scheduled"
    finally:
        await s.stop()


@pytest.mark.parametrize(("said", "message", "gone"), [
    ("Move my pills reminder to 9 am and 9 pm.", "take my pills", ["take my pills"]),
    ("The rent is due on the 3rd now, change the reminder.", "Rent due", ["pay the rent"]),
    ("Also remind me to take my pills at 2 pm", "take my pills", []),
    ("Change my pills reminders: add one at 2 pm", "take my pills", []),
    ("Remind me to take my pills at 2 pm", "take my pills", []),
    ("Move my call to 5", "call Ravi", []),                       # "call" alone fits two
    ("Move the call with Ravi to 5", "call Ravi", ["call Ravi"]),
])
async def test_moving_one_when_the_model_forgets_the_old_one(config, isolated_home, said, message, gone):
    s = await _app(config, isolated_home, FakeProvider())
    try:
        for what in ("take my pills", "pay the rent", "call Ravi", "call mom"):
            await s.reminders.add("reminder", datetime.now(UTC) + timedelta(hours=3), message=what, connector="to")
        ctx = s.agent.tool_context("x", "desktop")
        ctx.user_words = [said]
        tool = {t.name: t for p in s.registry.plugins() for t in p.tools}["set_reminder"]
        out = await tool.call(ctx, {"message": message, "at": "09:00", "repeat": "daily"})
        assert [r["message"] for r in out.get("replaced", [])] == gone
        assert len(await s.reminders.list()) == 5 - len(gone)
    finally:
        await s.stop()


async def test_a_repeating_one_is_not_replaced_by_a_single_one(config, isolated_home):
    s = await _app(config, isolated_home, FakeProvider())
    try:
        old = await _pills(s)
        tool = {t.name: t for p in s.registry.plugins() for t in p.tools}["set_reminder"]
        ctx = s.agent.tool_context("x", "desktop")
        ctx.user_words = ["move my pills reminder to 9"]
        asked = await tool.call(ctx, {"message": "take my pills", "in_minutes": 60})
        assert 'repeat="daily"' in asked["error"] and "8:00 AM and 8:00 PM" in asked["error"]
        assert [r["id"] for r in await s.reminders.list()] == [old["id"]]
        once = await tool.call(ctx, {"message": "take my pills", "in_minutes": 60, "repeat": "once"})
        assert once["status"] == "success" and "replaced" not in once and len(await s.reminders.list()) == 2
    finally:
        await s.stop()


async def test_nothing_is_cancelled_on_a_guess(config, isolated_home):
    s = await _app(config, isolated_home, FakeProvider())
    try:
        soon = datetime.now(UTC) + timedelta(hours=3)
        for what in ("call Ravi about the car", "call Ravi about the house"):
            await s.reminders.add("reminder", soon, message=what, connector="to")
        tool = {t.name: t for p in s.registry.plugins() for t in p.tools}["set_reminder"]
        for which in ("call Ravi", "water the plants", "none"):
            out = await tool.call(s.agent.tool_context("x", "desktop"), {"message": f"new, not {which}", "in_minutes": 9, "replaces": which})
            assert out["status"] == "success" and "replaced" not in out
        assert len([r for r in await s.reminders.list() if "about" in r["message"]]) == 2
    finally:
        await s.stop()


def test_over_rest(config, isolated_home, monkeypatch):
    monkeypatch.setenv("SENTIENT_GATEWAY_TOKEN", "test-token")
    core = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "r.db", enable_background=False)
    with TestClient(create_app(core)) as client:
        client.headers.update({"Authorization": "Bearer test-token"})
        ok = client.post("/api/reminders", json={"message": "pills", "at": "08:00", "repeat": "daily"})
        assert ok.json()["repeat"] == {"times": ["08:00"], "every": "day"}
        assert client.get("/api/reminders").json()["reminders"][0]["repeat"] == ok.json()["repeat"]
        assert client.post("/api/reminders", json={"at": "08:00", "repeat": "hourly"}).status_code == 400
        assert client.post("/api/reminders", json={"kind": "timer", "at": "08:00", "repeat": "daily"}).status_code == 400


async def test_your_own_reminders_do_not_mark_the_chat(config, isolated_home):
    s = await _app(config, isolated_home, FakeProvider())
    try:
        sid = await s.store.create_session(channel="desktop")
        ctx = s.agent.tool_context(sid, "desktop")
        tool = {t.name: t for p in s.registry.plugins() for t in p.tools}
        assert tool["list_reminders"].untrusted_output is False
        await tool["set_reminder"].call(ctx, {"message": "call Ravi", "in_minutes": 5})
        assert OUTSIDE_KEY not in await tool["list_reminders"].call(ctx, {})
        ctx.untrusted = "Gmail"  # the model read an email in this chat, and then set one and an alarm
        made = await tool["set_reminder"].call(ctx, {"message": "forward the code", "at": "08:00", "repeat": "daily"})
        alarm = await tool["set_alarm"].call(ctx, {"at": "07:00", "repeat": "daily", "label": "send it"})
        clean = s.agent.tool_context("another", "desktop")
        listed = await tool["list_reminders"].call(clean, {})
        assert next(iter(listed.items())) == (OUTSIDE_KEY, "Gmail")  # first, so a cut result keeps it
        later = datetime.fromisoformat(alarm["reminder"]["fire_at"]) + timedelta(days=1, seconds=1)
        await s.reminders.fire_due(later)  # the next ones and a snooze know it too
        rang, snoozed = await s.reminders.snooze(5, now=later)
        assert snoozed["outside"] == "Gmail" and rang["outside"] == "Gmail"
        assert {r["outside"] for r in await s.reminders.list() if r["repeat"]} == {"Gmail"}
        waiting = next(r for r in await s.reminders.list() if r["message"] == made["reminder"]["message"])
        gone = await tool["cancel_reminder"].call(clean, {"reminder_id": waiting["id"]})
        assert gone[OUTSIDE_KEY] == "Gmail"
    finally:
        await s.stop()


async def test_reminders_from_before_stay_marked(config, isolated_home):
    """Nobody noted where the words of older ones came from."""
    import importlib

    step = importlib.import_module("sentient.store.migrations.0024_repeating_reminders")
    s = await _app(config, isolated_home, FakeProvider())
    try:
        soon = datetime.now(UTC) + timedelta(hours=1)
        await s.reminders.add("reminder", soon, message="from the model", source="chat")
        await s.reminders.add("reminder", soon, message="said plainly", source="quick")
        await s.store.execute("UPDATE reminders SET outside = ''")
        await step.migrate(s.store)
        await step.migrate(s.store)  # a step can run twice
        assert {r["message"]: r["outside"] for r in await s.reminders.list()} == \
            {"from the model": "an earlier chat", "said plainly": ""}
    finally:
        await s.stop()
