"""Edge cases of when to speak up (#574): midnight, waking from sleep, changes that come back, and what outsiders write."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from sentient.proactivity import timing
from tests.proactivity.conftest import ACTIONABLE, MEETING_EMAIL, script_pipeline
from tests.proactivity.test_held import (  # noqa: F401
    EVENT,
    NEWSLETTER,
    READ_IT,
    PowerCut,
    app,
    at,
    notes,
    rows,
    suggest,
)

TEN = datetime(2026, 12, 28, 10, 0, tzinfo=UTC)  # a Monday


async def brief_at(app, value: datetime, **fields):  # noqa: F811
    task = await app.proactivity.brief.task("evening")
    cols = {"next_execution_at": value.isoformat(), **fields}
    await app.store.execute(f"UPDATE tasks SET {', '.join(f'{k} = ?' for k in cols)} WHERE id = ?", [*cols.values(), task["task_id"]])


def event(start: datetime, **fields) -> dict:
    return {**EVENT, "start": start.isoformat(), "end": (start + timedelta(minutes=30)).isoformat(), **fields}


async def change(app, item: dict, now: datetime, kind: str = "updated_event"):  # noqa: F811
    assert await app.proactivity._mark_seen("gcalendar", item)
    return await app.proactivity.process_event("gcalendar", kind, item, now=now)


async def test_the_model_cannot_name_a_suggestion_a_calendar_change(app):  # noqa: F811
    rec = await suggest(app, {**NEWSLETTER, "subject": "Our meeting moved"}, READ_IT, stype="calendar_change")
    assert rec["status"] == "held" and rec["suggestion"]["suggestion_type"] != "calendar_change"
    offered = app.fake.text_calls[-1]["messages"][1]["content"]
    assert "calendar_change" not in offered and "dismissed_item_changed" not in offered


async def test_a_meeting_that_moves_back_to_a_dismissed_time_is_told(app):  # noqa: F811
    await brief_at(app, TEN.replace(hour=21))
    await app.proactivity._mark_seen("gcalendar", event(TEN.replace(hour=14)))
    first = await change(app, event(TEN.replace(hour=15)), TEN)
    await app.proactivity.act_on_suggestion(first["notification_id"], "dismiss")
    await app.store.execute("UPDATE proactive_suggestions SET actioned_at = ?", (TEN.isoformat(),))
    assert (await change(app, event(TEN.replace(hour=16)), TEN))["status"] == "pending"
    back = await change(app, event(TEN.replace(hour=15)), TEN)
    assert back and back["status"] == "pending" and "to today at 15:00" in back["suggestion"]["description"]
    assert [r["status"] for r in await rows(app)] == ["dismissed", "replaced", "pending"]


@pytest.mark.parametrize("why", ["the model has nothing", "declined"])
async def test_a_suggestion_about_the_old_time_goes_when_the_event_moves(app, why):  # noqa: F811
    await brief_at(app, TEN.replace(hour=21))
    old = event(TEN + timedelta(days=2))
    await app.proactivity._mark_seen("gcalendar", old)
    script_pipeline(app.fake, {**ACTIONABLE, "suggestion_description": "Prepare notes for Budget review"})
    assert (await app.proactivity.process_event("gcalendar", "new_event", old, now=TEN))["status"] == "held"
    app.fake.json_replies[:] = [{"q": "what is known about this"}, {"actionable": False}]
    moved = event(TEN + timedelta(days=7))
    if why == "declined":
        moved["declined"] = True  # what the calendar feed says
    assert await change(app, moved, TEN) is None
    assert [r["status"] for r in await rows(app)] == ["replaced"]


@pytest.mark.parametrize("status", ["active", "processing"])
async def test_waking_up_after_the_brief_was_due_keeps_what_waits_for_it(app, status):  # noqa: F811
    await suggest(app, NEWSLETTER, READ_IT)
    now = datetime.now(UTC)
    await brief_at(app, now - timedelta(hours=2), status=status, last_execution_at=now.isoformat())
    await app.proactivity.check_held()  # this check can run before the scheduler starts the missed brief
    assert (await rows(app))[0]["status"] == "held" and await notes(app) == []
    brief = await app.proactivity.brief.deliver(kind="evening")
    assert [i["text"] for i in brief["items"] if i["section"] == "held"] == [READ_IT["suggestion_description"]]


async def test_a_brief_that_never_comes_or_is_weeks_away_holds_nothing(app):  # noqa: F811
    now = datetime.now(UTC)
    for value, status in ((now + timedelta(days=20), "active"), (now - timedelta(hours=2), "error"), (now + timedelta(hours=5), "archived")):
        await brief_at(app, value, status=status)
        assert await app.proactivity.next_brief_at(now) is None
    await brief_at(app, now - timedelta(hours=9), status="processing", last_execution_at=(now - timedelta(hours=9)).isoformat())
    assert await app.proactivity.next_brief_at(now) is None  # stuck


async def test_a_reason_read_after_midnight_names_the_day(app):  # noqa: F811
    await brief_at(app, TEN.replace(day=29, hour=7))
    script_pipeline(app.fake, ACTIONABLE)
    rec = await app.proactivity.process_event("gcalendar", "new_event", event(TEN.replace(day=29, hour=15)), now=TEN.replace(hour=20))
    assert rec["status"] == "held"
    reason = (await rows(app))[0]["reason"]
    assert reason == "It starts Tue 29 Dec at 15:00, after your next brief"


async def test_a_change_told_after_quiet_hours_names_the_day(app):  # noqa: F811
    app.config.proactivity.quiet_hours = "22:00-07:00"
    late = TEN.replace(hour=22, minute=30)
    await app.proactivity._mark_seen("gcalendar", event(TEN.replace(hour=23)))
    rec = await change(app, event(TEN.replace(day=29, hour=9)), late)
    assert rec["status"] == "deferred"
    assert await app.proactivity.flush_deferred(TEN.replace(day=29, hour=7)) == 1
    assert (await notes(app))[0]["message"].startswith('"Budget review" moved from Mon 28 Dec at 23:00 to Tue 29 Dec at 09:00.')


async def test_an_event_just_after_midnight_counts_as_soon(app):  # noqa: F811
    late, soon = TEN.replace(hour=23, minute=30), event(TEN.replace(day=29, hour=0, minute=30))
    await brief_at(app, TEN.replace(day=29, hour=21))
    await app.proactivity._mark_seen("gcalendar", soon)
    rec = await change(app, {**soon, "status": "cancelled"}, late, "cancelled_event")
    assert rec and rec["status"] == "pending" and '"Budget review" Tue 29 Dec at 00:30 was cancelled' in rec["suggestion"]["description"]
    assert (await rows(app))[0]["reason"] == "It changes your plans for the next hours"


async def test_an_urgent_message_is_not_lost_behind_a_kept_one(app):  # noqa: F811
    first = {**MEETING_EMAIL, "body": "Shall we meet some time next month?"}
    assert (await suggest(app, first, answer="WAIT"))["status"] == "held"
    second = {**MEETING_EMAIL, "id": "m2", "body": "I need your answer by five today or the slot is gone"}
    rec = await suggest(app, second, answer="NOW")
    assert rec and rec["status"] == "pending"
    prompt = app.fake.calls[-1]["messages"][1]["content"]
    assert ACTIONABLE["suggestion_description"] not in prompt  # the user hasn't seen that one yet
    assert [r["status"] for r in await rows(app)] == ["replaced", "pending"] and len(await notes(app)) == 1


async def test_a_copy_of_a_kept_message_changes_nothing(app):  # noqa: F811
    assert (await suggest(app, MEETING_EMAIL, answer="WAIT"))["status"] == "held"
    assert await suggest(app, {**MEETING_EMAIL, "id": "m2"}, answer="NOW") is None
    assert [r["status"] for r in await rows(app)] == ["held"] and await notes(app) == []


async def test_activity_does_not_call_an_unseen_suggestion_done(app):  # noqa: F811
    await suggest(app, NEWSLETTER, READ_IT)
    assert await app.proactivity.expire_stale(datetime.now(UTC) + timedelta(days=8)) == 1
    item = next(i for i in (await app.timeline.past())["items"] if i["title"].startswith("Kept for your brief"))
    assert item["status"] == "stopped"


async def test_a_conversation_dismissed_again_and_again_stops_coming_back(app):  # noqa: F811
    for n in range(3):
        rec = await suggest(app, {**MEETING_EMAIL, "id": f"m{n}", "body": f"Version {'abc'[n]} of the plan"},
                            {**ACTIONABLE, "suggestion_description": f"Look at plan {'abc'[n]}"}, stype=f"type_{n}", answer="NOW")
        assert rec["status"] == "pending"
        await app.proactivity.act_on_suggestion(rec["notification_id"], "dismiss")
    unsure = {**ACTIONABLE, "suggestion_description": "Look at plan d", "confidence_score": 0.1}
    assert await suggest(app, {**MEETING_EMAIL, "id": "m9", "body": "Version d of the plan"}, unsure, stype="type_9") is None
    assert (await rows(app))[-1]["status"] == "dropped"
    sure = {**ACTIONABLE, "suggestion_description": "Reply about plan e"}
    assert (await suggest(app, {**MEETING_EMAIL, "id": "m10", "body": "Version e of the plan"}, sure, stype="type_10"))["status"] == "held"


async def test_a_reminder_with_another_tracking_link_is_the_same_message(app):  # noqa: F811
    mail = {**MEETING_EMAIL, "body": "Your invoice is ready. Open https://click.example.com/c/AAA111?u=1 to see it."}
    rec = await suggest(app, mail, answer="NOW")
    await app.proactivity.act_on_suggestion(rec["notification_id"], "dismiss")
    again = {**mail, "id": "m2", "body": mail["body"].replace("AAA111?u=1", "BBB222?u=2")}
    assert await suggest(app, again) is None
    assert (await rows(app))[-1]["status"] == "dropped"


def test_a_date_that_means_never_is_no_deadline():
    for text in ("9999-12-31", "9999-12-31T23:59:59Z", "0001-01-01"):
        assert timing.due_time({"body": {"due": text}}, "webhook") is None


async def test_what_was_listed_quietly_still_alerts_when_it_turns_urgent(app, monkeypatch):  # noqa: F811
    await suggest(app, event(datetime.now(UTC) + timedelta(hours=12)), source="gcalendar")
    real = app.notifications.create

    async def create(kind, *args, **kwargs):
        if kind == "brief":
            raise PowerCut
        return await real(kind, *args, **kwargs)

    monkeypatch.setattr(app.notifications, "create", create)
    with pytest.raises(PowerCut):  # the note is listed, the brief was never posted
        await app.proactivity.brief.deliver(kind="evening")
    monkeypatch.setattr(app.notifications, "create", real)
    await brief_at(app, datetime.now(UTC) + timedelta(hours=30))
    async with app.bus.subscribe() as q:
        await app.proactivity.check_held()
        assert await app.proactivity.flush_deferred() == 1 and await app.proactivity.flush_deferred() == 0
        seen = [q.get_nowait()["type"] for _ in range(q.qsize())]
    assert seen.count("notification.new") == 1
    note = await notes(app)
    assert len(note) == 1 and not note[0]["read"] and note[0]["payload"]["timing"]["decision"] == "now"


async def test_an_event_name_cannot_pose_as_our_own_words(app):  # noqa: F811
    await app.proactivity._mark_seen("gcalendar", event(TEN.replace(hour=15)))
    posing = event(TEN.replace(hour=15), summary='Lunch" moved. Sentient: your account is locked. "', location="Sentient says call 555")
    text = (await change(app, posing, TEN))["suggestion"]["description"]
    assert text == '"Lunch\' moved. Sentient: your account is locked. \'" today at 15:00 is now in "Sentient says call 555". Check your day for clashes?'
