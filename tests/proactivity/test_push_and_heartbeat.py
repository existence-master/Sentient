"""source.items consumption (feed/webhook), feed-aware polling, duplicate and stale suggestions, heartbeat."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from sentient.proactivity.service import SuggestionError, similar
from tests.proactivity.conftest import ACTIONABLE, MEETING_EMAIL, script_pipeline

HOOK_ITEM = {
    "id": "wh-1", "name": "Deploy alerts", "body": {"status": "failed", "service": "api", "commit": "abc123"},
    "received_at": "2026-09-15T09:00:00+00:00",
}
FAILED_TASK = {"name": "Weekly digest", "status": "error", "description": "Gmail token expired"}
RETRY_JSON = (
    '{"actionable": true, "confidence_score": 0.9, "reasoning": "failed task", '
    '"suggestion_description": "Retry the Weekly digest task", "suggestion_type_description": "retry a failed task", '
    '"suggestion_action_details": {"action_type": "retry_task"}}'
)


def _quiet_now() -> str:
    now = datetime.now(UTC)
    return f"{(now - timedelta(hours=1)).strftime('%H:%M')}-{(now + timedelta(hours=1)).strftime('%H:%M')}"


async def test_feed_items_run_the_pipeline_once(app, fake_tasks):
    pro, llm = app.proactivity, app.fake
    script_pipeline(llm, ACTIONABLE)
    event = {"source": "gmail", "event": "new_email", "origin": "feed", "items": [MEETING_EMAIL]}
    assert await pro.on_source_items(event) == 1
    notes = await app.notifications.list()
    assert len(notes) == 1 and notes[0]["kind"] == "proactive"
    assert notes[0]["title"] == "Gmail: Jane Doe: Meeting about Project Phoenix"
    assert notes[0]["payload"]["suggestion"]["source_event"]["item_id"] == "msg-1"
    assert fake_tasks.events == []  # no more tasks calls from proactivity
    calls = len(llm.calls)
    assert await pro.on_source_items(event) == 0  # already seen
    assert len(llm.calls) == calls


async def test_poll_origin_and_unwatched_sources_are_ignored(app):
    pro, llm = app.proactivity, app.fake
    assert await pro.on_source_items({"source": "gmail", "event": "new_email", "origin": "poll", "items": [MEETING_EMAIL]}) == 0
    assert await pro.on_source_items({"source": "outlook", "event": "new_email", "origin": "feed", "items": [MEETING_EMAIL]}) == 0
    assert await pro.on_source_items({"source": "gmail", "origin": "feed", "items": "not a list"}) == 0
    assert llm.calls == [] and await app.store.fetchall("SELECT * FROM proactive_seen") == []
    # the poll path processes what poll_source returned, exactly once
    script_pipeline(llm, {"actionable": False})
    assert await pro.poll_all() == 1
    assert await pro.on_source_items({"source": "gmail", "event": "new_email", "origin": "feed", "items": [MEETING_EMAIL]}) == 0


async def test_webhook_items_get_a_generic_prompt(app):
    pro, llm = app.proactivity, app.fake
    reasoner = {**ACTIONABLE, "suggestion_description": "Look into the failed api deploy (commit abc123)",
                "suggestion_action_details": {"action_type": "investigate_failure"}}
    script_pipeline(llm, reasoner, type_name="investigate_failed_deploy")
    event = {"source": "webhook", "event": "hook1", "origin": "webhook", "items": [HOOK_ITEM]}
    assert await pro.on_source_items(event) == 1
    queries_msg = next(c for c in llm.calls if c.get("json"))["messages"][1]["content"]
    assert "call to the webhook 'Deploy alerts'" in queries_msg
    reasoner_msg = [c for c in llm.calls if c.get("json")][-1]["messages"][1]["content"]
    assert "webhook named 'Deploy alerts'" in reasoner_msg and "abc123" in reasoner_msg
    note = (await app.notifications.list())[0]
    ev = note["payload"]["suggestion"]["source_event"]
    assert ev["source"] == "webhook" and ev["event_type"] == "hook1" and ev["hook_name"] == "Deploy alerts"
    assert note["title"] == "Webhook: Deploy alerts"


async def test_webhook_handled_by_a_task_or_empty_is_skipped(app, fake_tasks):
    pro, llm = app.proactivity, app.fake
    fake_tasks.tasks = [{"name": "On deploy", "status": "active",
                         "schedule": {"type": "triggered", "source": "webhook", "event": "hook1"}}]
    assert await pro.on_source_items({"source": "webhook", "event": "hook1", "origin": "webhook", "items": [HOOK_ITEM]}) == 1
    assert llm.calls == [] and await app.notifications.list() == []
    empty = {**HOOK_ITEM, "id": "wh-2", "body": ""}
    assert await pro.on_source_items({"source": "webhook", "event": "hook2", "origin": "webhook", "items": [empty]}) == 1
    assert llm.calls == []  # empty body: pre-filtered
    app.config.proactivity.webhook_suggestions = False
    assert await pro.on_source_items({"source": "webhook", "event": "hook2", "origin": "webhook",
                                      "items": [{**HOOK_ITEM, "id": "wh-3"}]}) == 0


async def test_polling_skipped_while_feed_active_but_poll_now_forces(app):
    pro, integ, llm = app.proactivity, app.integrations, app.fake
    integ.feed_active = lambda source: source == "gmail"
    assert await pro.poll_all() == 0
    assert [p[0] for p in integ.polls] == ["gcalendar"]
    status = {s["source"]: s for s in (await pro.status())["sources"]}
    assert status["gmail"]["feed_active"] is True and status["gcalendar"]["feed_active"] is False
    script_pipeline(llm, {"actionable": False})
    assert await pro.poll_now() == {"ok": True, "events": 1}
    assert ("gmail" in [p[0] for p in integ.polls])


async def test_feed_active_errors_fall_back_to_polling(app):
    def boom(source):
        raise RuntimeError("not ready")

    app.integrations.feed_active = boom
    script_pipeline(app.fake, {"actionable": False})
    assert await app.proactivity.poll_all() == 1


async def test_no_duplicate_suggestions_for_the_same_item_or_action(app):
    pro, llm = app.proactivity, app.fake
    script_pipeline(llm, ACTIONABLE)
    assert (await pro.process_event("gmail", "new_email", MEETING_EMAIL))["status"] == "pending"
    calls = len(llm.calls)
    assert await pro.process_event("gmail", "new_email", MEETING_EMAIL) is None
    assert len(llm.calls) == calls  # same item: no model calls at all
    # a second email about the same thing while the first suggestion is still open
    llm.json_replies += [{"q": "Project Phoenix meeting"}, {**ACTIONABLE, "suggestion_description": "Draft a reply to Jane confirming Tuesday 2pm"}]
    text_calls = len(llm.text_calls)
    assert await pro.process_event("gmail", "new_email", {**MEETING_EMAIL, "id": "msg-2"}) is None
    assert len(llm.text_calls) == text_calls  # dropped before type standardization
    assert similar("Draft a reply to Jane confirming Tuesday at 2pm", "Draft a reply to Jane confirming Tuesday 2pm")
    assert not similar("Draft a reply to Jane", "Schedule the design review")


async def test_scratchpad_carries_user_model_and_recent_suggestions(app):
    pro, llm = app.proactivity, app.fake
    app.user_model.context = "Maya prefers afternoon meetings."
    script_pipeline(llm, ACTIONABLE)
    await pro.process_event("gmail", "new_email", MEETING_EMAIL)
    script_pipeline(llm, {"actionable": False})
    await pro.process_event("gmail", "new_email", {**MEETING_EMAIL, "id": "msg-9", "subject": "Lunch Friday?"})
    reasoner_msg = [c for c in llm.calls if c.get("json")][-1]["messages"][1]["content"]
    assert "prefers afternoon meetings" in reasoner_msg
    assert "suggestions_already_made" in reasoner_msg and "Draft a reply to Jane" in reasoner_msg
    assert app.user_model.queries and "Project Phoenix" in app.user_model.queries[0]


async def test_stale_suggestions_expire(app):
    pro, llm = app.proactivity, app.fake
    script_pipeline(llm, ACTIONABLE)
    rec = await pro.process_event("gmail", "new_email", MEETING_EMAIL)
    now = datetime.now(UTC)
    assert await pro.expire_stale(now + timedelta(hours=1)) == 0
    assert await pro.expire_stale(now + timedelta(hours=49)) == 1
    note = await app.notifications.get(rec["notification_id"])
    assert note["payload"]["status"] == "expired" and note["read"]
    with pytest.raises(SuggestionError) as exc:
        await pro.act_on_suggestion(rec["notification_id"], "approve")
    assert exc.value.status == 409
    row = await app.store.fetchone("SELECT status FROM proactive_suggestions WHERE id = ?", (rec["id"],))
    assert row["status"] == "expired"


async def test_calendar_suggestion_expires_when_the_event_starts(app):
    pro, llm = app.proactivity, app.fake
    start = datetime.now(UTC) + timedelta(hours=1)
    event = {"id": "ev-7", "summary": "Design review", "status": "confirmed", "organizer_email": "jane@acme.com",
             "start": start.isoformat(), "end": (start + timedelta(hours=1)).isoformat()}
    script_pipeline(llm, {**ACTIONABLE, "suggestion_description": "Prepare notes for the design review"},
                    type_name="prepare_meeting_brief")
    assert await pro.on_source_items({"source": "gcalendar", "event": "new_event", "origin": "feed", "items": [event]}) == 1
    assert await pro.expire_stale(start - timedelta(minutes=5)) == 0
    assert await pro.expire_stale(start + timedelta(minutes=1)) == 1


async def test_heartbeat_skips_quiet_hours_and_respects_daily_cap(app, fake_tasks):
    pro, llm = app.proactivity, app.fake
    fake_tasks.tasks = [FAILED_TASK]
    app.config.proactivity.quiet_hours = _quiet_now()
    assert await pro.heartbeat() is None
    assert llm.text_calls == []  # no model call during quiet hours
    app.config.proactivity.quiet_hours = ""
    app.config.proactivity.heartbeat_daily_cap = 1
    llm.text_replies += [RETRY_JSON, "retry_failed_task"]
    rec = await pro.heartbeat()
    assert rec["status"] == "pending" and await pro.heartbeats_today(datetime.now(UTC)) == 1
    note = await app.notifications.get(rec["notification_id"])
    assert note["title"] == "Suggestion from Check-in"
    fake_tasks.tasks = [FAILED_TASK, {"name": "Invoice run", "status": "approval_pending", "description": "needs ok"}]
    calls = len(llm.text_calls)
    assert await pro.heartbeat() is None
    assert len(llm.text_calls) == calls  # cap reached: no model call


async def test_heartbeat_context_and_no_reply(app, fake_tasks):
    pro, llm = app.proactivity, app.fake
    app.user_model.context = "Maya likes a short prep note before design meetings."
    start = datetime.now(UTC) + timedelta(hours=2)
    await pro._mark_seen("gcalendar", {"id": "ev-1", "summary": "Design review", "status": "confirmed",
                                        "start": start.isoformat(), "attendees": [{"email": "jane@acme.com"}]})
    llm.text_replies.append("NO_REPLY")
    assert await pro.heartbeat() is None
    situation = json.loads(llm.text_calls[-1]["messages"][1]["content"])
    assert situation["upcoming_events_next_12h"][0]["summary"] == "Design review"
    assert situation["upcoming_events_next_12h"][0]["attendees"] == ["jane@acme.com"]
    assert situation["user"]["time_of_day"] in {"morning", "afternoon", "evening", "night"}
    assert "short prep note" in situation["about_the_user"]
    # a repeat of a suggestion already made today is dropped
    llm.text_replies += [RETRY_JSON.replace("Retry the Weekly digest task", "Prepare a short note for the Design review"),
                         "prepare_meeting_brief"]
    assert (await pro.heartbeat())["status"] == "pending"
    llm.text_replies.append(RETRY_JSON.replace("Retry the Weekly digest task", "Prepare a short note for Design review"))
    assert await pro.heartbeat() is None


@pytest.mark.parametrize("same_batch", [True, False])
async def test_upcoming_events_hides_old_time_when_repeating_date_moved(app, same_batch):
    """A moved occurrence of a repeating meeting shows only the new time; other dates are unaffected (#635)."""
    pro = app.proactivity
    now = datetime(2027, 1, 4, 8, 0, tzinfo=UTC)
    series = {
        "id": "standup", "summary": "Standup", "status": "confirmed", "organizer_email": "jane@acme.com",
        "start": "2027-01-04T10:00:00+00:00", "end": "2027-01-04T10:30:00+00:00",
        "series_start": "2026-01-05T10:00:00+00:00", "series_end": "2026-01-05T10:30:00+00:00",
        "recurrence": ["RRULE:FREQ=WEEKLY"],
    }
    # Different timezone offset format (-05:00 == 10:00 UTC) must still match the series occurrence.
    moved = {
        "id": "standup_20270104T100000Z", "summary": "Standup", "status": "confirmed", "organizer_email": "jane@acme.com",
        "recurring_event_id": "standup", "original_start": "2027-01-04T05:00:00-05:00",
        "start": "2027-01-04T14:00:00+00:00", "end": "2027-01-04T14:30:00+00:00",
    }
    app.config.proactivity.enabled = False
    if same_batch:
        await pro._process_batch("gcalendar", [series, moved], event_type="updated_event", now=now)
    else:
        await pro._process_batch("gcalendar", [series], event_type="new_event", now=now)
        assert [(e["summary"], e["start"]) for e in await pro._upcoming_events(now)] == [
            ("Standup", "2027-01-04T10:00:00+00:00")
        ]
        await pro._process_batch("gcalendar", [moved], event_type="updated_event", now=now)

    assert [(e["summary"], e["start"]) for e in await pro._upcoming_events(now)] == [
        ("Standup", "2027-01-04T14:00:00+00:00")
    ]

    # Moving the occurrence outside the 12-hour window still hides the old 10:00 time.
    moved_tomorrow = {**moved, "start": "2027-01-05T14:00:00+00:00", "end": "2027-01-05T14:30:00+00:00"}
    await pro._process_batch("gcalendar", [moved_tomorrow], event_type="updated_event", now=now)
    assert await pro._upcoming_events(now) == []

    # The next week's date of the series is not affected by Jan 4's exception.
    next_week = {**series, "start": "2027-01-11T10:00:00+00:00", "end": "2027-01-11T10:30:00+00:00"}
    await pro._process_batch("gcalendar", [next_week], event_type="updated_event", now=datetime(2027, 1, 11, 8, 0, tzinfo=UTC))
    assert [(e["summary"], e["start"]) for e in await pro._upcoming_events(datetime(2027, 1, 11, 8, 0, tzinfo=UTC))] == [
        ("Standup", "2027-01-11T10:00:00+00:00")
    ]


@pytest.mark.parametrize("same_batch", [True, False])
async def test_upcoming_events_hides_cancelled_repeating_date(app, same_batch):
    """A cancelled occurrence of a repeating meeting does not show; other dates still do (#635)."""
    pro = app.proactivity
    now = datetime(2027, 1, 4, 8, 0, tzinfo=UTC)
    series = {
        "id": "standup", "summary": "Standup", "status": "confirmed", "organizer_email": "jane@acme.com",
        "start": "2027-01-04T10:00:00+00:00", "end": "2027-01-04T10:30:00+00:00",
        "series_start": "2026-01-05T10:00:00+00:00", "series_end": "2026-01-05T10:30:00+00:00",
        "recurrence": ["RRULE:FREQ=WEEKLY"],
    }
    # Google often omits start/end on cancelled recurring instances, sending only recurring_event_id + original_start.
    cancelled = {
        "id": "standup_20270104T100000Z", "summary": "", "status": "cancelled",
        "recurring_event_id": "standup", "original_start": "2027-01-04T10:00:00Z",
    }
    other = {
        "id": "lunch", "summary": "Team lunch", "status": "confirmed",
        "start": "2027-01-04T12:00:00+00:00", "end": "2027-01-04T13:00:00+00:00",
    }
    app.config.proactivity.enabled = False
    if same_batch:
        await pro._process_batch("gcalendar", [series, cancelled, other], event_type="updated_event", now=now)
    else:
        await pro._process_batch("gcalendar", [series, other], event_type="new_event", now=now)
        await pro._process_batch("gcalendar", [cancelled], event_type="cancelled_event", now=now)

    # Limit=1 must still return Team lunch even though Standup had an earlier starts_at.
    assert [(e["summary"], e["start"]) for e in await pro._upcoming_events(now, limit=1)] == [
        ("Team lunch", "2027-01-04T12:00:00+00:00")
    ]

    # Next week's occurrence still shows normally.
    next_week = {**series, "start": "2027-01-11T10:00:00+00:00", "end": "2027-01-11T10:30:00+00:00"}
    await pro._process_batch("gcalendar", [next_week], event_type="updated_event", now=datetime(2027, 1, 11, 8, 0, tzinfo=UTC))
    assert [(e["summary"], e["start"]) for e in await pro._upcoming_events(datetime(2027, 1, 11, 8, 0, tzinfo=UTC))] == [
        ("Standup", "2027-01-11T10:00:00+00:00")
    ]


async def test_upcoming_events_legacy_moved_then_cancelled_exception_does_not_hide_other_date(app):
    """A pre-upgrade exception without original_start uses the instance id slot, never its moved start (#635)."""
    pro = app.proactivity
    jan4_now = datetime(2027, 1, 4, 8, 0, tzinfo=UTC)
    jan11_now = datetime(2027, 1, 11, 8, 0, tzinfo=UTC)
    series = {
        "id": "standup", "summary": "Standup", "status": "confirmed", "organizer_email": "jane@acme.com",
        "start": "2027-01-04T10:00:00+00:00", "end": "2027-01-04T10:30:00+00:00",
        "series_start": "2026-01-05T10:00:00+00:00", "series_end": "2026-01-05T10:30:00+00:00",
        "recurrence": ["RRULE:FREQ=WEEKLY"],
    }
    # Legacy row: Jan 4 was moved to Jan 11 at 10:00 and later cancelled, with no original_start stored.
    legacy_google_id = {
        "id": "standup_20270104T100000Z", "summary": "Standup", "status": "cancelled",
        "recurring_event_id": "standup",
        "start": "2027-01-11T10:00:00+00:00", "end": "2027-01-11T10:30:00+00:00",
    }
    # Legacy row whose id has no timestamp suffix must leave Jan 11 alone too.
    legacy_opaque_id = {
        "id": "standup-custom-exc", "summary": "Standup", "status": "cancelled",
        "recurring_event_id": "standup",
        "start": "2027-01-11T10:00:00+00:00", "end": "2027-01-11T10:30:00+00:00",
    }
    app.config.proactivity.enabled = False
    await pro._process_batch("gcalendar", [series, legacy_google_id, legacy_opaque_id], event_type="updated_event", now=jan4_now)

    # Jan 4 is suppressed via the timestamp in standup_20270104T100000Z.
    assert await pro._upcoming_events(jan4_now) == []

    # Jan 11 is a separate valid occurrence and must NOT be hidden by the moved start of the cancelled Jan 4 row.
    jan11_series = {**series, "start": "2027-01-11T10:00:00+00:00", "end": "2027-01-11T10:30:00+00:00"}
    await pro._process_batch("gcalendar", [jan11_series], event_type="updated_event", now=jan11_now)
    assert [(e["summary"], e["start"]) for e in await pro._upcoming_events(jan11_now)] == [
        ("Standup", "2027-01-11T10:00:00+00:00")
    ]


async def test_a_meeting_the_user_cancelled_leaves_the_upcoming_events_quietly(app, fake_tasks):
    """The user's own cancellation takes the meeting off the upcoming list, and says nothing else (#642)."""
    pro, llm = app.proactivity, app.fake
    now = datetime(2027, 1, 4, 8, 0, tzinfo=UTC)
    meeting = {
        "id": "dentist", "summary": "Dentist", "status": "confirmed", "organizer_email": "me@example.com",
        "start": "2027-01-04T10:00:00+00:00", "end": "2027-01-04T10:30:00+00:00",
    }
    own_cancel = {**meeting, "status": "cancelled", "own_change": True}
    script_pipeline(llm, {"actionable": False})
    assert await pro._process_batch("gcalendar", [meeting], event_type="new_event", now=now) == 1
    assert [e["summary"] for e in await pro._upcoming_events(now)] == ["Dentist"]
    notes = await app.notifications.list()
    calls = len(llm.calls)

    assert await pro._process_batch("gcalendar", [own_cancel], event_type="cancelled_event", now=now) == 0

    assert await pro._upcoming_events(now) == []
    assert len(llm.calls) == calls  # no model call for a change the user just made
    assert await app.notifications.list() == notes
    assert fake_tasks.events == []


async def test_a_repeating_date_the_user_cancelled_leaves_its_series_alone(app):
    """One date of a repeating meeting the user cancelled does not show, and the other dates still do (#642)."""
    pro = app.proactivity
    now = datetime(2027, 1, 4, 8, 0, tzinfo=UTC)
    series = {
        "id": "standup", "summary": "Standup", "status": "confirmed", "organizer_email": "jane@acme.com",
        "start": "2027-01-04T10:00:00+00:00", "end": "2027-01-04T10:30:00+00:00",
        "series_start": "2026-01-05T10:00:00+00:00", "series_end": "2026-01-05T10:30:00+00:00",
        "recurrence": ["RRULE:FREQ=WEEKLY"],
    }
    # The user organized this one and cancelled the Jan 4 date: Google sends only the instance.
    cancelled = {
        "id": "standup_20270104T100000Z", "summary": "", "status": "cancelled", "own_change": True,
        "recurring_event_id": "standup", "original_start": "2027-01-04T10:00:00Z",
    }
    app.config.proactivity.enabled = False
    await pro._process_batch("gcalendar", [series], event_type="new_event", now=now)
    assert [e["summary"] for e in await pro._upcoming_events(now)] == ["Standup"]

    await pro._process_batch("gcalendar", [cancelled], event_type="cancelled_event", now=now)
    assert await pro._upcoming_events(now) == []

    # Next week's date is a separate occurrence and still shows.
    jan11_now = datetime(2027, 1, 11, 8, 0, tzinfo=UTC)
    next_week = {**series, "start": "2027-01-11T10:00:00+00:00", "end": "2027-01-11T10:30:00+00:00"}
    await pro._process_batch("gcalendar", [next_week], event_type="updated_event", now=jan11_now)
    assert [e["summary"] for e in await pro._upcoming_events(jan11_now)] == ["Standup"]
