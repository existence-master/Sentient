"""Meetings the user cancels or declines update the stored copy and nothing else (#642)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from sentient.integrations.plugins.gcalendar import cancelled_item, normalize_event
from tests.proactivity.conftest import app, fake_tasks  # noqa: F401

NOW = datetime(2027, 1, 4, 8, 0, tzinfo=UTC)
MEETING = {
    "id": "ev-1", "summary": "Design review", "status": "confirmed",
    "start": {"dateTime": "2027-01-04T10:00:00Z"}, "end": {"dateTime": "2027-01-04T11:00:00Z"},
}
INSTANCE = {
    **MEETING, "id": "standup_20270104T100000Z", "recurringEventId": "standup",
    "originalStartTime": {"dateTime": "2027-01-04T10:00:00Z"},
}
MINE = {"organizer": {"self": True}}
DECLINED = {"attendees": [{"self": True, "responseStatus": "declined"}]}


@pytest.mark.parametrize("event", [MEETING, INSTANCE])
@pytest.mark.parametrize("own", [MINE, DECLINED])
async def test_own_cancellation_only_updates_the_stored_copy(app, event, own):  # noqa: F811
    pro = app.proactivity
    app.config.proactivity.enabled = False
    await pro._process_batch("gcalendar", [normalize_event(event)], event_type="new_event", now=NOW)
    assert len(await pro._upcoming_events(NOW)) == 1

    app.config.proactivity.enabled = True
    item = await cancelled_item(app.integrations, {**event, **own, "status": "cancelled"}, NOW, lookup=False)
    assert item["own_change"] is True
    item.pop("_key")
    item.pop("_event")

    assert await pro._process_batch("gcalendar", [item], event_type="cancelled_event", now=NOW) == 0
    assert await pro._upcoming_events(NOW) == []
    assert app.fake.calls == []


async def test_declining_hides_the_meeting_and_accepting_brings_it_back(app):  # noqa: F811
    pro = app.proactivity
    app.config.proactivity.enabled = False
    meeting = normalize_event(MEETING)
    await pro._process_batch("gcalendar", [meeting], event_type="new_event", now=NOW)

    await pro._process_batch("gcalendar", [{**meeting, "declined": True}], event_type="updated_event", now=NOW)
    assert await pro._upcoming_events(NOW) == []

    await pro._process_batch("gcalendar", [dict(meeting)], event_type="updated_event", now=NOW)
    assert len(await pro._upcoming_events(NOW)) == 1


async def test_one_that_cant_be_noted_doesnt_lose_the_others(app, monkeypatch):  # noqa: F811
    pro, note = app.proactivity, app.proactivity._mark_seen
    app.config.proactivity.enabled = False
    other = {**MEETING, "id": "ev-2", "summary": "Lunch"}
    await pro._process_batch("gcalendar", [normalize_event(MEETING), normalize_event(other)], event_type="new_event", now=NOW)

    async def broken(source, item, *args):
        if item["id"] == "ev-1":
            raise OSError("disk")
        return await note(source, item, *args)

    monkeypatch.setattr(pro, "_mark_seen", broken)
    gone = [{**normalize_event(e), "status": "cancelled", "own_change": True} for e in (MEETING, other)]
    await pro._process_batch("gcalendar", gone, event_type="cancelled_event", now=NOW)
    assert [e["summary"] for e in await pro._upcoming_events(NOW)] == ["Design review"]
