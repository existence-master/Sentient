"""Batch grouping of calendar changes and repeating-event detection (#601)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from sentient.proactivity import timing
from sentient.proactivity.service import ProactiveEngine
from tests.proactivity.conftest import ACTIONABLE
from tests.proactivity.test_held import app, notes, rows  # noqa: F401

# A Monday at 09:00 UTC
MONDAY = datetime(2026, 12, 28, 9, 0, tzinfo=UTC)


def series_events(
    *,
    count: int = 10,
    first_day: datetime,
    summary: str = "Design sync",
    series_id: str = "design-sync",
    organizer: str = "jane@acme.com",
    updated: datetime | None = None,
    status: str = "confirmed",
) -> list[dict]:
    items = []
    for i in range(count):
        start = first_day + timedelta(weeks=i)
        ev = {
            "id": f"{series_id}_{start:%Y%m%dT%H%M%SZ}",
            "recurring_event_id": series_id,
            "summary": summary,
            "organizer_email": organizer,
            "start": start.isoformat(),
            "end": (start + timedelta(minutes=30)).isoformat(),
            "status": status,
        }
        if updated is not None:
            ev["updated"] = updated.isoformat()
        items.append(ev)
    return items


@pytest.mark.parametrize("replies", [
    [{**ACTIONABLE, "suggestion_description": "Design sync moved to Thursdays, 10 events — check Thursday conflicts?"}],
    [{**ACTIONABLE, "confidence_score": 0.6, "suggestion_description": "Low confidence reply"}],
    [{"actionable": False}],
    ["not json", {**ACTIONABLE, "suggestion_description": "Design sync moved to Thursdays, 10 events — check conflicts?"}],
])
async def test_moving_ten_event_series_gives_one_suggestion_and_at_most_two_model_calls(app, replies):  # noqa: F811
    pro = app.proactivity
    tuesday = datetime.now(UTC).replace(hour=10, minute=0, second=0, microsecond=0)
    days_to_tue = (1 - tuesday.weekday()) % 7 or 7
    first_tue = tuesday + timedelta(days=days_to_tue + 7)
    original = series_events(count=10, first_day=first_tue)
    for ev in original:
        assert await pro._mark_seen("gcalendar", ev)

    first_thu = first_tue + timedelta(days=2)
    moved = [
        {**orig, "start": (first_thu + timedelta(weeks=i)).isoformat(), "end": (first_thu + timedelta(weeks=i, minutes=30)).isoformat()}
        for i, orig in enumerate(original)
    ]

    app.config.proactivity.context_agent_rounds = 2
    app.fake.json_replies.extend(replies)

    count = await pro.on_source_items({"source": "gcalendar", "event": "updated_event", "origin": "feed", "items": moved})
    assert count == 10

    total_model_calls = len(app.fake.calls) + len(app.fake.text_calls)
    assert total_model_calls <= 2

    all_rows = await rows(app, "id, status, description, payload")
    assert len(all_rows) == 1
    assert all_rows[0]["status"] == "held"
    assert "Design sync" in all_rows[0]["description"]
    assert "Thursdays" in all_rows[0]["description"]
    assert "10 events" in all_rows[0]["description"]
    # All 10 members are persisted on the suggestion for task approval and later invalidation.
    payload = json.loads(all_rows[0]["payload"])["suggestion"]
    assert len(payload["action_details"]["events"]) == 10
    assert len(payload["source_event"]["member_ids"]) == 10


async def test_today_change_keeps_exact_details_when_distant_meeting_also_changes(app):  # noqa: F811
    pro = app.proactivity
    now = MONDAY
    board_orig = {
        "id": "board-1", "summary": "Board call", "organizer_email": "alice@acme.com",
        "start": now.replace(hour=15).isoformat(), "end": now.replace(hour=16).isoformat(), "status": "confirmed",
    }
    distant_orig = {
        "id": "far-1", "summary": "Quarterly planning", "organizer_email": "alice@acme.com",
        "start": (now + timedelta(days=10)).isoformat(), "end": (now + timedelta(days=10, hours=1)).isoformat(),
        "status": "confirmed",
    }
    for ev in (board_orig, distant_orig):
        assert await pro._mark_seen("gcalendar", ev)

    board_moved = {**board_orig, "start": now.replace(hour=16).isoformat(), "end": now.replace(hour=17).isoformat()}
    distant_moved = {**distant_orig, "start": (now + timedelta(days=11)).isoformat(), "end": (now + timedelta(days=11, hours=1)).isoformat()}

    app.fake.json_replies.extend([{"q": "Quarterly planning"}, {"actionable": False}])
    await pro._process_batch("gcalendar", [board_moved, distant_moved], event_type="updated_event", now=now)

    all_rows = await rows(app, "status, decision, description")
    assert len(all_rows) == 1
    assert (all_rows[0]["status"], all_rows[0]["decision"]) == ("pending", "now")
    assert '"Board call" moved from today at 15:00 to today at 16:00' in all_rows[0]["description"]


async def test_ongoing_event_location_change_is_still_urgent(app):  # noqa: F811
    pro = app.proactivity
    now = MONDAY
    ongoing = {
        "id": "live-1", "summary": "Standup", "organizer_email": "alice@acme.com",
        "start": now.replace(hour=8, minute=50).isoformat(), "end": now.replace(hour=9, minute=20).isoformat(),
        "location": "Room A", "status": "confirmed",
    }
    assert await pro._mark_seen("gcalendar", ongoing)
    moved_room = {**ongoing, "location": "Room B"}
    await pro._process_batch("gcalendar", [moved_room], event_type="updated_event", now=now)
    assert len(app.fake.calls) + len(app.fake.text_calls) == 0
    all_rows = await rows(app, "status, decision, description")
    assert len(all_rows) == 1
    assert (all_rows[0]["status"], all_rows[0]["decision"]) == ("pending", "now")
    assert 'is now in "Room B"' in all_rows[0]["description"]
    # Remains valid while the meeting is still running, and expires once it ends.
    assert await pro.expire_stale(now=now + timedelta(minutes=5)) == 0
    assert (await rows(app, "status"))[0]["status"] == "pending"
    assert await pro.expire_stale(now=now + timedelta(minutes=25)) == 1
    assert (await rows(app, "status"))[0]["status"] == "expired"


async def test_second_group_from_same_organizer_is_not_dropped(app):  # noqa: F811
    pro = app.proactivity
    future = datetime.now(UTC).replace(hour=14, minute=0, second=0, microsecond=0) + timedelta(days=5)
    batch1_orig = [
        {"id": "b1-a", "summary": "Design review", "organizer_email": "alice@acme.com",
         "start": (future + timedelta(days=0)).isoformat(), "end": (future + timedelta(days=0, hours=1)).isoformat(), "status": "confirmed"},
        {"id": "b1-b", "summary": "Budget sync", "organizer_email": "alice@acme.com",
         "start": (future + timedelta(days=1)).isoformat(), "end": (future + timedelta(days=1, hours=1)).isoformat(), "status": "confirmed"},
    ]
    batch2_orig = [
        {"id": "b2-a", "summary": "Hiring debrief", "organizer_email": "alice@acme.com",
         "start": (future + timedelta(days=2)).isoformat(), "end": (future + timedelta(days=2, hours=1)).isoformat(), "status": "confirmed"},
        {"id": "b2-b", "summary": "Launch checklist", "organizer_email": "alice@acme.com",
         "start": (future + timedelta(days=3)).isoformat(), "end": (future + timedelta(days=3, hours=1)).isoformat(), "status": "confirmed"},
    ]
    for ev in (*batch1_orig, *batch2_orig):
        assert await pro._mark_seen("gcalendar", ev)

    batch1_moved = [
        {**ev, "start": (future + timedelta(days=i, hours=2)).isoformat(), "end": (future + timedelta(days=i, hours=3)).isoformat(),
         "updated": (MONDAY + timedelta(seconds=10 * i)).isoformat()}
        for i, ev in enumerate(batch1_orig)
    ]
    batch2_moved = [
        {**ev, "start": (future + timedelta(days=i + 2, hours=2)).isoformat(), "end": (future + timedelta(days=i + 2, hours=3)).isoformat(),
         "updated": (MONDAY + timedelta(minutes=8, seconds=10 * i)).isoformat()}
        for i, ev in enumerate(batch2_orig)
    ]
    app.fake.json_replies.extend([{"actionable": False}, {"actionable": False}])

    # Also verify two >5 min buckets from the same organizer in ONE batch stay separate.
    await pro._process_batch("gcalendar", batch1_moved + batch2_moved, event_type="updated_event", now=MONDAY + timedelta(minutes=8))

    all_rows = await rows(app, "status, description")
    assert len(all_rows) == 2
    assert all(r["status"] == "held" for r in all_rows)
    assert '"Design review"' in all_rows[0]["description"] and '"Budget sync"' in all_rows[0]["description"]
    assert '"Hiring debrief"' in all_rows[1]["description"] and '"Launch checklist"' in all_rows[1]["description"]


async def test_repeating_meeting_rollover_and_upgrade_do_not_false_alert(app):  # noqa: F811
    pro = app.proactivity
    # 1. Pre-upgrade stored item without recurrence gaining recurrence alone is not a change.
    legacy = {
        "id": "standup-1", "summary": "Standup", "organizer_email": "jane@acme.com",
        "start": "2026-01-05T11:58:00+00:00", "end": "2026-01-05T12:15:00+00:00", "status": "confirmed",
    }
    assert await pro._mark_seen("gcalendar", legacy)
    upgraded = {
        **legacy,
        "start": "2026-12-28T11:58:00+00:00", "end": "2026-12-28T12:15:00+00:00",
        "series_start": "2026-01-05T11:58:00+00:00", "series_end": "2026-01-05T12:15:00+00:00",
        "recurrence": ["RRULE:FREQ=DAILY"],
    }
    assert not await pro._mark_seen("gcalendar", upgraded)

    # 2. Natural rollover to tomorrow after today's standup ended (e.g. an RSVP) is NOT a move,
    #    but refreshes stored occurrence dates so upcoming queries see the next occurrence.
    rolled = {**upgraded, "start": "2026-12-29T11:58:00+00:00", "end": "2026-12-29T12:15:00+00:00"}
    assert not await pro._mark_seen("gcalendar", rolled)
    seen_row = await app.store.fetchone(
        "SELECT starts_at, item FROM proactive_seen WHERE source = 'gcalendar' AND item_id = 'standup-1'"
    )
    assert seen_row["starts_at"] == "2026-12-29T11:58:00+00:00"
    assert json.loads(seen_row["item"])["start"] == "2026-12-29T11:58:00+00:00"

    # 3. Changing the recurrence rule IS detected as a real change.
    changed_rule = {**rolled, "recurrence": ["RRULE:FREQ=WEEKLY;BYDAY=TH"]}
    assert await pro._mark_seen("gcalendar", changed_rule)
    assert timing.moved(changed_rule)

    # 4. Non-recurring event fingerprint is unchanged (no trailing separator).
    plain = {"id": "p1", "summary": "Lunch", "start": "2026-12-28T12:00:00+00:00", "end": "2026-12-28T13:00:00+00:00"}
    assert timing.fingerprint(plain, "gcalendar") == timing.fingerprint({**plain, "recurrence": None}, "gcalendar")


async def test_one_failing_group_does_not_lose_other_groups(app, monkeypatch):  # noqa: F811
    pro = app.proactivity
    future = datetime.now(UTC).replace(hour=10, minute=0, second=0, microsecond=0) + timedelta(days=6)
    g1 = series_events(count=2, first_day=future, summary="Alpha", series_id="alpha", organizer="a@acme.com")
    g2 = series_events(count=2, first_day=future + timedelta(days=1), summary="Beta", series_id="beta", organizer="b@acme.com")
    for ev in (*g1, *g2):
        assert await pro._mark_seen("gcalendar", ev)

    moved = [
        {**ev, "start": (future + timedelta(days=2, weeks=i)).isoformat(), "end": (future + timedelta(days=2, weeks=i, minutes=30)).isoformat()}
        for i, ev in enumerate(g1)
    ] + [
        {**ev, "start": (future + timedelta(days=3, weeks=i)).isoformat(), "end": (future + timedelta(days=3, weeks=i, minutes=30)).isoformat()}
        for i, ev in enumerate(g2)
    ]

    real_group = pro.process_calendar_group

    async def boom_on_alpha(source, items, **kwargs):
        if kwargs.get("group_key") == "series:alpha":
            raise RuntimeError("transient error on alpha")
        return await real_group(source, items, **kwargs)

    monkeypatch.setattr(pro, "process_calendar_group", boom_on_alpha)
    app.fake.json_replies.append({"actionable": False})

    await pro._process_batch("gcalendar", moved, event_type="updated_event", now=MONDAY)
    all_rows = await rows(app, "status, description")
    assert len(all_rows) == 1
    assert '"Beta"' in all_rows[0]["description"]


async def test_later_day_cancelled_group_says_nothing_and_invalidates_member(app):  # noqa: F811
    pro = app.proactivity
    future = datetime.now(UTC).replace(hour=10, minute=0, second=0, microsecond=0) + timedelta(days=6)
    orig = series_events(count=2, first_day=future)
    for ev in orig:
        assert await pro._mark_seen("gcalendar", ev)

    # First move both so a grouped suggestion exists under member 0, covering both member 0 and member 1.
    moved = [
        {**ev, "start": (future + timedelta(days=1, weeks=i)).isoformat(), "end": (future + timedelta(days=1, weeks=i, minutes=30)).isoformat()}
        for i, ev in enumerate(orig)
    ]
    app.fake.json_replies.append({"actionable": False})
    await pro._process_batch("gcalendar", moved, event_type="updated_event", now=MONDAY)
    assert [r["status"] for r in await rows(app, "status")] == ["held"]

    # Prune in-memory cache, then cancel ONLY member 1 on a later day -> grouped suggestion is invalidated, nothing new.
    pro._recent_cal_groups.clear()
    calls_before = len(app.fake.calls) + len(app.fake.text_calls)
    cancelled_one = {**moved[1], "status": "cancelled"}
    await pro._process_batch("gcalendar", [cancelled_one], event_type="cancelled_event", now=MONDAY + timedelta(minutes=10))
    assert len(app.fake.calls) + len(app.fake.text_calls) == calls_before
    assert [r["status"] for r in await rows(app, "status")] == ["replaced"]

    # Cancelling a whole multi-event group on a later day also stays silent and replaces older suggestions.
    other = series_events(count=2, first_day=future + timedelta(days=2), summary="Sync 2", series_id="sync-2")
    for ev in other:
        assert await pro._mark_seen("gcalendar", ev)
    other_moved = [
        {**ev, "start": (future + timedelta(days=3, weeks=i)).isoformat(), "end": (future + timedelta(days=3, weeks=i, minutes=30)).isoformat()}
        for i, ev in enumerate(other)
    ]
    app.fake.json_replies.append({"actionable": False})
    await pro._process_batch("gcalendar", other_moved, event_type="updated_event", now=MONDAY + timedelta(minutes=20))
    calls_before_group_cancel = len(app.fake.calls) + len(app.fake.text_calls)
    await pro._process_batch(
        "gcalendar", [{**ev, "status": "cancelled"} for ev in other_moved],
        event_type="cancelled_event", now=MONDAY + timedelta(minutes=30),
    )
    assert len(app.fake.calls) + len(app.fake.text_calls) == calls_before_group_cancel
    assert all(r["status"] == "replaced" for r in await rows(app, "status"))


async def test_description_only_change_does_not_say_moved(app):  # noqa: F811
    pro = app.proactivity
    future = datetime.now(UTC).replace(hour=10, minute=0, second=0, microsecond=0) + timedelta(days=6)
    # Never seen before (no changed_from): must say "changed", not "moved".
    unseen = series_events(count=3, first_day=future)
    app.fake.json_replies.append({"actionable": False})
    await pro.on_source_items({"source": "gcalendar", "event": "updated_event", "origin": "feed", "items": unseen})
    all_rows = await rows(app, "description")
    assert len(all_rows) == 1
    assert '"Design sync" changed, 3 events' in all_rows[0]["description"]
    assert "moved" not in all_rows[0]["description"]


async def test_split_series_delivery_within_window_coalesces_into_one_suggestion(app):  # noqa: F811
    pro = app.proactivity
    tuesday = datetime.now(UTC).replace(hour=10, minute=0, second=0, microsecond=0)
    days_to_tue = (1 - tuesday.weekday()) % 7 or 7
    first_tue = tuesday + timedelta(days=days_to_tue + 7)
    original = series_events(count=10, first_day=first_tue)
    for ev in original:
        assert await pro._mark_seen("gcalendar", ev)

    first_thu = first_tue + timedelta(days=2)
    moved = [
        {**orig, "start": (first_thu + timedelta(weeks=i)).isoformat(), "end": (first_thu + timedelta(weeks=i, minutes=30)).isoformat()}
        for i, orig in enumerate(original)
    ]
    app.fake.json_replies.append({"actionable": False})

    await pro._process_batch("gcalendar", moved[:6], event_type="updated_event", now=MONDAY)
    calls_after_first = len(app.fake.calls) + len(app.fake.text_calls)
    await pro._process_batch("gcalendar", moved[6:], event_type="updated_event", now=MONDAY + timedelta(minutes=1))

    assert len(app.fake.calls) + len(app.fake.text_calls) == calls_after_first <= 2
    open_rows = [r for r in await rows(app, "status, description") if r["status"] != "replaced"]
    assert len(open_rows) == 1
    assert "10 events" in open_rows[0]["description"]


async def test_one_change_then_nine_more_uses_at_most_two_model_calls(app):  # noqa: F811
    pro = app.proactivity
    first_tue = MONDAY + timedelta(days=8, hours=1)  # next Tuesday at 10:00 UTC
    original = series_events(count=10, first_day=first_tue)
    for ev in original:
        assert await pro._mark_seen("gcalendar", ev)

    first_thu = first_tue + timedelta(days=2)
    moved = [
        {**orig, "start": (first_thu + timedelta(weeks=i)).isoformat(), "end": (first_thu + timedelta(weeks=i, minutes=30)).isoformat()}
        for i, orig in enumerate(original)
    ]
    # Singleton first batch uses formulate_queries + run_reasoner (2 calls, non-actionable).
    app.fake.json_replies.extend([{"q": "Design sync"}, {"actionable": False}])

    await pro._process_batch("gcalendar", moved[:1], event_type="updated_event", now=MONDAY)
    await pro._process_batch("gcalendar", moved[1:], event_type="updated_event", now=MONDAY + timedelta(minutes=1))

    assert len(app.fake.calls) + len(app.fake.text_calls) <= 2
    open_rows = [r for r in await rows(app, "status, description") if r["status"] != "replaced"]
    assert len(open_rows) == 1
    assert "Design sync" in open_rows[0]["description"] and "10 events" in open_rows[0]["description"]


async def test_a_group_left_with_one_change_can_grow_later(app):  # noqa: F811
    """The user isn't going to one of the two, so one is left, and a third comes a minute later."""
    pro = app.proactivity
    original = series_events(count=3, first_day=MONDAY + timedelta(days=8, hours=1))
    for ev in original:
        assert await pro._mark_seen("gcalendar", ev)
    moved = [{**ev, "start": (timing.parse_time(ev["start"]) + timedelta(days=1)).isoformat(),
              "end": (timing.parse_time(ev["end"]) + timedelta(days=1)).isoformat()} for ev in original]
    app.fake.json_replies.extend([{"q": "Design sync"}, {"actionable": False}])
    await pro._process_batch("gcalendar", [moved[0], {**moved[1], "declined": True}], event_type="updated_event", now=MONDAY)
    await pro._process_batch("gcalendar", moved[2:], event_type="updated_event", now=MONDAY + timedelta(minutes=1))
    assert len(app.fake.calls) + len(app.fake.text_calls) <= 2
    open_rows = [r for r in await rows(app, "status, description") if r["status"] != "replaced"]
    assert len(open_rows) == 1 and "2 events" in open_rows[0]["description"]


async def test_one_item_that_cannot_be_noted_does_not_lose_the_others(app, monkeypatch):  # noqa: F811
    pro = app.proactivity
    handled, mark = [], pro._mark_seen

    async def mark_seen(source, item, *args):
        if item["id"] == "b":
            raise OSError("database is locked")
        return await mark(source, item, *args)

    async def handle_item(source, item, **_):
        handled.append(item["id"])

    monkeypatch.setattr(pro, "_mark_seen", mark_seen)
    monkeypatch.setattr(pro, "handle_item", handle_item)
    await pro._process_batch("gmail", [{"id": i, "subject": i} for i in "abc"], now=MONDAY)
    assert handled == ["a", "c"]


def test_a_series_joins_the_group_of_its_dates_and_else_its_organizers():
    def series(sid):
        return {"id": sid, "recurrence": ["RRULE:FREQ=WEEKLY"], "organizer_email": "jane@acme.com"}, "updated_event"

    date = {"id": "sync_20270105T100000Z", "recurring_event_id": "sync", "organizer_email": "jane@acme.com"}, "updated_event"
    group = ProactiveEngine._group_calendar_changes
    assert [(key, len(items)) for key, _, items in group([series("sync"), date])] == [("series:sync", 2)]
    assert [key for key, _, _ in group([series("sync")], {"series:sync"})] == ["series:sync"]  # a date came a moment ago
    assert [(key, len(items)) for key, _, items in group([series("sync"), series("retro")])] == [("organizer:jane@acme.com", 2)]


def moved_by_a_day(events: list[dict]) -> list[dict]:
    def later(value):
        return (timing.parse_time(value) + timedelta(days=1)).isoformat()

    return [{**ev, "start": later(ev["start"]), "end": later(ev["end"])} for ev in events]


@pytest.mark.parametrize("told", [True, False])
async def test_a_later_cancellation_takes_its_event_out_of_the_group_without_an_alert(app, monkeypatch, told):  # noqa: F811
    pro = app.proactivity
    original = series_events(count=3, first_day=MONDAY + timedelta(days=8, hours=1))
    for ev in original:
        assert await pro._mark_seen("gcalendar", ev)
    moved, alerts = moved_by_a_day(original), []
    app.fake.json_replies.append({"actionable": False})
    if told:
        monkeypatch.setattr(timing, "decide", lambda *a, **k: timing.Decision(timing.NOW, "test"))
    await pro._process_batch("gcalendar", moved, event_type="updated_event", now=MONDAY)
    create = app.notifications.create

    async def noted(*args, **kwargs):
        alerts.append(not kwargs.get("silent"))
        return await create(*args, **kwargs)

    monkeypatch.setattr(app.notifications, "create", noted)
    calls = len(app.fake.calls) + len(app.fake.text_calls)
    for n, ev in enumerate(moved[1:]):
        await pro._process_batch(
            "gcalendar", [{**ev, "status": "cancelled"}], event_type="cancelled_event", now=MONDAY + timedelta(minutes=n + 1)
        )
    assert len(app.fake.calls) + len(app.fake.text_calls) == calls and alerts == ([False, False] if told else [])
    found = await rows(app, "status, description, item_id")
    assert [r["status"] for r in found] == ["replaced", "replaced", "pending" if told else "held"]
    assert "2 events" in found[1]["description"] and "events" not in found[2]["description"]
    assert found[2]["item_id"] == moved[0]["id"]

    await pro._process_batch(  # the last one goes too: nothing is left to say
        "gcalendar", [{**moved[0], "status": "cancelled"}], event_type="cancelled_event", now=MONDAY + timedelta(minutes=4)
    )
    assert {r["status"] for r in await rows(app, "status")} == {"replaced"} and True not in alerts


async def test_own_cancellation_keeps_the_rest_of_the_group(app):  # noqa: F811
    pro = app.proactivity
    original = series_events(count=3, first_day=MONDAY + timedelta(days=8, hours=1))
    for ev in original:
        assert await pro._mark_seen("gcalendar", ev)
    moved = moved_by_a_day(original)
    app.fake.json_replies.append({"actionable": False})
    await pro._process_batch("gcalendar", moved, event_type="updated_event", now=MONDAY)

    await pro._process_batch(
        "gcalendar", [{**moved[1], "status": "cancelled", "own_change": True}],
        event_type="cancelled_event", now=MONDAY + timedelta(minutes=1),
    )

    found = await rows(app, "status, description")
    assert [r["status"] for r in found] == ["replaced", "held"]
    assert "2 events" in found[1]["description"]


async def test_a_series_that_arrives_before_its_dates_still_makes_one_group(app):  # noqa: F811
    pro = app.proactivity
    dates = series_events(count=4, first_day=MONDAY + timedelta(days=8, hours=1))
    series = {**dates[0], "id": "design-sync", "recurrence": ["RRULE:FREQ=WEEKLY"]}
    series.pop("recurring_event_id")
    other = {**dates[0], "id": "retro", "summary": "Retro"}
    other.pop("recurring_event_id")
    for ev in (series, other, *dates):
        assert await pro._mark_seen("gcalendar", ev)
    first, later = moved_by_a_day([series, other]), moved_by_a_day(dates)
    app.fake.json_replies.append({"actionable": False})
    await pro._process_batch("gcalendar", first, event_type="updated_event", now=MONDAY)
    calls = len(app.fake.calls) + len(app.fake.text_calls)
    for n, part in enumerate((later[:2], later[2:])):
        await pro._process_batch("gcalendar", part, event_type="updated_event", now=MONDAY + timedelta(minutes=n + 1))
    assert len(app.fake.calls) + len(app.fake.text_calls) == calls
    left = [r for r in await rows(app, "status, payload") if r["status"] != "replaced"]
    assert len(left) == 1
    assert set(json.loads(left[0]["payload"])["suggestion"]["source_event"]["member_ids"]) == {
        "design-sync", "retro", *(d["id"] for d in dates)}
