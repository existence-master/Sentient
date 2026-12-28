"""Batch grouping of calendar changes and repeating-event detection (#601)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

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


@pytest.mark.parametrize("model_actionable", [True, False])
async def test_moving_ten_event_series_gives_one_suggestion_and_at_most_two_model_calls(app, model_actionable):  # noqa: F811
    pro = app.proactivity
    # Seed 10 Tuesday events in proactive_seen.
    tuesday = datetime.now(UTC).replace(hour=10, minute=0, second=0, microsecond=0)
    days_to_tue = (1 - tuesday.weekday()) % 7 or 7
    first_tue = tuesday + timedelta(days=days_to_tue + 7)
    original = series_events(count=10, first_day=first_tue)
    for ev in original:
        assert await pro._mark_seen("gcalendar", ev)

    # Move all 10 events from Tuesdays to Thursdays (+2 days), keeping the same IDs.
    first_thu = first_tue + timedelta(days=2)
    moved = [
        {**orig, "start": (first_thu + timedelta(weeks=i)).isoformat(), "end": (first_thu + timedelta(weeks=i, minutes=30)).isoformat()}
        for i, orig in enumerate(original)
    ]

    app.config.proactivity.context_agent_rounds = 2  # even with live search enabled, grouped changes stay <= 2 calls
    if model_actionable:
        app.fake.json_replies.append({
            **ACTIONABLE,
            "suggestion_description": "Design sync moved to Thursdays, 10 events — check Thursday conflicts?",
            "suggestion_type_description": "calendar_series_change",
        })
        app.fake.text_replies.append("calendar_series_change")
    else:
        app.fake.json_replies.append({"actionable": False})

    count = await pro.on_source_items({"source": "gcalendar", "event": "updated_event", "origin": "feed", "items": moved})
    assert count == 10

    total_model_calls = len(app.fake.calls) + len(app.fake.text_calls)
    assert total_model_calls <= 2

    all_rows = await rows(app, "id, status, description")
    assert len(all_rows) == 1
    assert all_rows[0]["status"] == "held"
    assert "Design sync" in all_rows[0]["description"]
    assert "Thursdays" in all_rows[0]["description"]
    assert "10 events" in all_rows[0]["description"]


async def test_moving_series_touching_today_gives_one_urgent_suggestion_with_zero_model_calls(app):  # noqa: F811
    pro = app.proactivity
    now = datetime.now(UTC).replace(hour=9, minute=0, second=0, microsecond=0)
    first_orig = now + timedelta(days=3)
    original = series_events(count=10, first_day=first_orig)
    for ev in original:
        assert await pro._mark_seen("gcalendar", ev)

    # Move first instance to today at 15:00, rest to subsequent weeks.
    today_slot = now.replace(hour=15)
    moved = [
        {**orig, "start": (today_slot + timedelta(weeks=i)).isoformat(), "end": (today_slot + timedelta(weeks=i, minutes=30)).isoformat()}
        for i, orig in enumerate(original)
    ]

    await pro._process_batch("gcalendar", moved, event_type="updated_event", now=now)
    assert len(app.fake.calls) + len(app.fake.text_calls) == 0

    all_rows = await rows(app, "status, decision, description")
    assert len(all_rows) == 1
    assert (all_rows[0]["status"], all_rows[0]["decision"]) == ("pending", "now")
    assert "10 events" in all_rows[0]["description"]
    assert len(await notes(app)) == 1


async def test_same_organizer_changes_within_window_group_together(app):  # noqa: F811
    pro = app.proactivity
    future = datetime.now(UTC).replace(hour=14, minute=0, second=0, microsecond=0) + timedelta(days=5)
    originals = [
        {"id": f"org-ev-{i}", "summary": f"Review {i}", "organizer_email": "alice@acme.com",
         "start": (future + timedelta(days=i)).isoformat(), "end": (future + timedelta(days=i, hours=1)).isoformat(), "status": "confirmed"}
        for i in range(4)
    ]
    for ev in originals:
        assert await pro._mark_seen("gcalendar", ev)

    moved = [
        {**ev, "start": (future + timedelta(days=i, hours=2)).isoformat(), "end": (future + timedelta(days=i, hours=3)).isoformat(),
         "updated": (MONDAY + timedelta(seconds=30 * i)).isoformat()}
        for i, ev in enumerate(originals)
    ]
    app.fake.json_replies.append({"actionable": False})

    await pro.on_source_items({"source": "gcalendar", "event": "updated_event", "origin": "feed", "items": moved})
    assert len(app.fake.calls) + len(app.fake.text_calls) <= 2

    all_rows = await rows(app, "status, description")
    assert len(all_rows) == 1
    assert "4 calendar events from alice@acme.com moved" in all_rows[0]["description"]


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

    # First 6 arrive, then 4 more arrive 1 minute later.
    await pro._process_batch("gcalendar", moved[:6], event_type="updated_event", now=MONDAY)
    calls_after_first = len(app.fake.calls) + len(app.fake.text_calls)
    await pro._process_batch("gcalendar", moved[6:], event_type="updated_event", now=MONDAY + timedelta(minutes=1))

    assert len(app.fake.calls) + len(app.fake.text_calls) == calls_after_first <= 2
    open_rows = [r for r in await rows(app, "status, description") if r["status"] != "replaced"]
    assert len(open_rows) == 1
    assert "10 events" in open_rows[0]["description"]
