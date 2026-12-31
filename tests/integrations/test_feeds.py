"""Change feeds (Gmail history, Calendar sync tokens), the shared seen record, backoff and feed_active."""

from __future__ import annotations

import base64
import json
import time
from datetime import UTC, datetime, timedelta

import httpx
import pytest
import respx

from sentient.integrations import feeds as feeds_mod
from sentient.integrations.base import IntegrationError
from sentient.proactivity.prefilter import event_pre_filter

GMAIL = "gmail.googleapis.com"
MSG_PATH = "/gmail/v1/users/me/messages"
HISTORY = "/gmail/v1/users/me/history"
PROFILE = "/gmail/v1/users/me/profile"
CAL = "www.googleapis.com"
EVENTS = "/calendar/v3/calendars/primary/events"


def b64(s: str) -> str:
    return base64.urlsafe_b64encode(s.encode()).decode().rstrip("=")


async def connect_google(app, keychain, plugin_id: str) -> None:
    keychain["google_oauth_client"] = json.dumps({"client_id": "cid", "client_secret": "csec"})
    await app.integrations.store_credentials(plugin_id, {"access_token": "at1", "refresh_token": "rt1",
                                                         "expires_at": time.time() + 3600})
    await app.integrations.mark_connected(plugin_id, "me@example.com")


def gmail_message(mid: str, frm: str, subject: str, body: str, labels=("INBOX", "UNREAD")) -> dict:
    headers = [{"name": "From", "value": frm}, {"name": "To", "value": "me@example.com"},
               {"name": "Subject", "value": subject}]
    return {"id": mid, "threadId": f"t-{mid}", "snippet": subject, "labelIds": list(labels),
            "internalDate": str(int(datetime(2026, 9, 15, 9, 0, tzinfo=UTC).timestamp() * 1000)),
            "payload": {"mimeType": "text/plain", "headers": headers, "body": {"data": b64(body)}}}


def drain(q) -> list[dict]:
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


def source_items(events: list[dict]) -> list[dict]:
    return [e["data"] for e in events if e["type"] == "source.items"]


def added(*pairs: tuple[str, list[str]]) -> dict:
    return {"messagesAdded": [{"message": {"id": mid, "labelIds": labels}} for mid, labels in pairs]}


# ----------------------------------------------------------------------------- gmail history
async def test_gmail_history_bootstrap_incremental_privacy_and_dedupe(app, keychain):
    mgr = app.integrations
    await connect_google(app, keychain, "gmail")
    await mgr.set_privacy_filters("gmail", {"emails": ["boss@x.com"]})
    with respx.mock() as router:
        profile = router.get(host=GMAIL, path=PROFILE).mock(
            return_value=httpx.Response(200, json={"emailAddress": "me@example.com", "historyId": "100"}))
        history = router.get(host=GMAIL, path=HISTORY).mock(return_value=httpx.Response(200, json={
            "historyId": "105",
            "history": [{"id": "101", **added(("m1", ["INBOX", "UNREAD"]))},
                        {"id": "102", **added(("m2", ["INBOX"]), ("s1", ["SENT"]))}]}))
        router.get(host=GMAIL, path=f"{MSG_PATH}/m1").mock(return_value=httpx.Response(200, json=gmail_message(
            "m1", "Boss <boss@x.com>", "Salary", "Let's talk.")))
        router.get(host=GMAIL, path=f"{MSG_PATH}/m2").mock(return_value=httpx.Response(200, json=gmail_message(
            "m2", "Jane <jane@y.com>", "Lunch", "Lunch at 1?")))
        async with app.bus.subscribe() as q:
            first = await mgr.feeds.sync("gmail")
            assert not history.called and profile.call_count == 1
            second = await mgr.feeds.sync("gmail")
            params = history.calls.last.request.url.params
            third = await mgr.feeds.sync("gmail")  # the same history again: nothing new
            events = drain(q)
    assert first == {"ok": True, "emitted": 0, "rebaselined": True}
    assert params["startHistoryId"] == "100" and params["labelId"] == "INBOX"
    assert params["historyTypes"] == "messageAdded"
    assert second == {"ok": True, "emitted": 1, "rebaselined": False} and third["emitted"] == 0
    batches = source_items(events)
    assert len(batches) == 1
    batch = batches[0]
    assert (batch["source"], batch["event"], batch["origin"]) == ("gmail", "new_email", "feed")
    item = batch["items"][0]
    assert item["id"] == "m2" and item["sender_email"] == "jane@y.com" and "_key" not in item
    assert set(item) == {"id", "thread_id", "from", "sender_email", "to", "subject", "snippet", "body", "date",
                         "labels", "url", "cc", "message_id", "headers"}  # cc, message_id, headers: #159
    st = await mgr.feeds.state("gmail")
    assert st["cursor"] == "105" and st["status"] == "ok" and st["failures"] == 0 and st["emitted"] == 1
    # the privacy-filtered message is recorded as seen so it can never leak later
    keys = {r["item_key"] for r in await app.store.fetchall("SELECT item_key FROM integration_seen WHERE source='gmail'")}
    assert keys == {"m1", "m2"}


async def test_gmail_expired_history_rebaselines_without_flooding(app, keychain):
    mgr = app.integrations
    await connect_google(app, keychain, "gmail")
    await mgr.feeds.save("gmail", cursor="5")
    with respx.mock() as router:  # any message fetch would be an unmocked request and fail the test
        router.get(host=GMAIL, path=HISTORY).mock(
            return_value=httpx.Response(404, json={"error": {"message": "Requested entity was not found."}}))
        router.get(host=GMAIL, path=PROFILE).mock(return_value=httpx.Response(200, json={"historyId": "900"}))
        async with app.bus.subscribe() as q:
            res = await mgr.feeds.sync("gmail")
            events = drain(q)
    assert res == {"ok": True, "emitted": 0, "rebaselined": True}
    assert source_items(events) == []
    st = await mgr.feeds.state("gmail")
    assert st["cursor"] == "900" and st["failures"] == 0 and "expired" in st["note"]


# ----------------------------------------------------------------------------- calendar sync tokens
def cal_event(eid: str, summary: str, *, created: datetime, updated: datetime, start: datetime,
              status: str = "confirmed") -> dict:
    return {"id": eid, "summary": summary, "description": "", "status": status, "htmlLink": f"https://cal/{eid}",
            "created": created.isoformat().replace("+00:00", "Z"), "updated": updated.isoformat().replace("+00:00", "Z"),
            "start": {"dateTime": start.isoformat()}, "end": {"dateTime": (start + timedelta(hours=1)).isoformat()},
            "attendees": [], "organizer": {"email": "me@example.com"}}


async def test_calendar_sync_token_new_updated_privacy_and_410(app, keychain):
    mgr = app.integrations
    await connect_google(app, keychain, "gcalendar")
    await mgr.set_privacy_filters("gcalendar", {"keywords": ["therapy"]})
    now = datetime.now(UTC)
    soon = now + timedelta(days=2)
    fresh = cal_event("e1", "Dinner", created=now, updated=now + timedelta(seconds=5), start=soon)
    moved = cal_event("e0", "Standup", created=now - timedelta(days=30), updated=now, start=soon)
    private = cal_event("e5", "Therapy", created=now, updated=now, start=soon)
    gone = cal_event("e9", "Cancelled", created=now, updated=now, start=soon, status="cancelled")
    past = cal_event("e8", "Yesterday", created=now, updated=now, start=now - timedelta(days=1))
    full_syncs: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        p = request.url.params
        if "syncToken" not in p:
            if p.get("pageToken") == "p2":
                full_syncs.append("done")
                return httpx.Response(200, json={"items": [fresh, moved], "nextSyncToken": f"full{len(full_syncs)}"})
            return httpx.Response(200, json={"items": [cal_event("old", "Old", created=now, updated=now, start=soon)],
                                             "nextPageToken": "p2"})
        if p["syncToken"] == "full1":
            return httpx.Response(200, json={"items": [fresh, moved, private, gone, past], "nextSyncToken": "s2"})
        return httpx.Response(410, json={"error": {"message": "Sync token is no longer valid, a full sync is required."}})

    with respx.mock() as router:
        route = router.get(host=CAL, path=EVENTS).mock(side_effect=handler)
        async with app.bus.subscribe() as q:
            baseline = await mgr.feeds.sync("gcalendar")
            baseline_events = drain(q)
            changes = await mgr.feeds.sync("gcalendar")
            change_events = drain(q)
            expired = await mgr.feeds.sync("gcalendar")
            expired_events = drain(q)
        assert all("timeMin" not in c.request.url.params for c in route.calls)
    assert baseline == {"ok": True, "emitted": 0, "rebaselined": True} and source_items(baseline_events) == []
    assert changes == {"ok": True, "emitted": 3, "rebaselined": False}
    by_event = {b["event"]: [i["id"] for i in b["items"]] for b in source_items(change_events)}
    assert by_event == {"new_event": ["e1"], "updated_event": ["e0"], "cancelled_event": ["e9"]}
    assert all(b["origin"] == "feed" and b["source"] == "gcalendar" for b in source_items(change_events))
    assert expired == {"ok": True, "emitted": 0, "rebaselined": True}
    assert source_items(expired_events) == []  # the full resync re-lists e1/e0 but never re-emits them
    st = await mgr.feeds.state("gcalendar")
    assert st["cursor"] == "full2" and "resync" in st["note"]
    triggers = (await mgr.integration("gcalendar"))["triggers"]
    assert [t["event"] for t in triggers] == ["new_event", "updated_event"]


async def test_cancelled_events_are_looked_up_and_the_users_own_are_marked(app, keychain):
    """Google promises only the id of a cancelled event (#574). One the user cancelled or declined themselves still
    comes through, marked ``own_change`` so the stored copy hears it without a suggestion (#642)."""
    mgr = app.integrations
    await connect_google(app, keychain, "gcalendar")
    now = datetime.now(UTC)
    full = cal_event("e1", "Dentist", created=now, updated=now, start=now + timedelta(hours=3), status="cancelled")
    mine = {**full, "id": "e2", "organizer": {"email": "me@example.com", "self": True}}
    declined = {**full, "id": "e3", "attendees": [{"email": "me@example.com", "self": True, "responseStatus": "declined"}]}
    bare = [{"id": "e1", "status": "cancelled"}, {"id": "e4", "status": "cancelled"}]
    with respx.mock() as router:
        router.get(host=CAL, path=EVENTS).mock(return_value=httpx.Response(200, json={"items": [*bare, mine, declined]}))
        router.get(host=CAL, path=f"{EVENTS}/e1").mock(return_value=httpx.Response(200, json=full))
        router.get(host=CAL, path=f"{EVENTS}/e4").mock(return_value=httpx.Response(404))
        async with app.bus.subscribe() as q:
            polled = await mgr.poll_source("gcalendar", None)
            events = source_items(drain(q))
    assert [(i["id"], i["summary"], i["status"], bool(i.get("own_change"))) for i in polled] == [
        ("e1", "Dentist", "cancelled", False),
        ("e4", "", "cancelled", False),
        ("e2", "Dentist", "cancelled", True),
        ("e3", "Dentist", "cancelled", True),
    ]
    assert [b["event"] for b in events] == ["cancelled_event"]


async def test_events_the_user_declined_say_so(app, keychain):
    """Moving one the user isn't going to must not interrupt them (#574)."""
    mgr = app.integrations
    await connect_google(app, keychain, "gcalendar")
    now = datetime.now(UTC)
    going = cal_event("e1", "Dentist", created=now, updated=now, start=now + timedelta(hours=3))
    going["organizer"] = {"email": "jane@example.com"}
    not_going = {**going, "id": "e2", "attendees": [{"email": "me@example.com", "self": True, "responseStatus": "declined"}]}
    with respx.mock() as router:
        router.get(host=CAL, path=EVENTS).mock(return_value=httpx.Response(200, json={"items": [going, not_going]}))
        polled = await mgr.poll_source("gcalendar", None)
    assert [(i["id"], i.get("declined")) for i in polled] == [("e1", None), ("e2", True)]
    assert [event_pre_filter(i, "gcalendar", "me@example.com") for i in polled] == [True, False]


async def test_calendar_feed_uses_next_upcoming_date_for_repeating_meetings(app, keychain):
    """A changed repeating meeting whose first date is in the past still emits with its next upcoming date (#601)."""
    mgr = app.integrations
    await connect_google(app, keychain, "gcalendar")
    await mgr.feeds.save("gcalendar", cursor="s1")
    now = datetime.now(UTC)
    past_start = (now - timedelta(days=60)).replace(minute=0, second=0, microsecond=0)
    active_series = {
        **cal_event("rec1", "Design sync", created=past_start, updated=now, start=past_start),
        "recurrence": ["RRULE:FREQ=WEEKLY"],
    }
    ended_series = {
        **cal_event("rec_done", "Old bootcamp", created=past_start, updated=now, start=past_start),
        "recurrence": ["RRULE:FREQ=WEEKLY;COUNT=2"],
    }
    all_day_start = (now - timedelta(days=30)).date()
    all_day_series = {
        "id": "rec_day",
        "summary": "Monthly review",
        "status": "confirmed",
        "created": past_start.isoformat().replace("+00:00", "Z"),
        "updated": now.isoformat().replace("+00:00", "Z"),
        "start": {"date": all_day_start.isoformat()},
        "end": {"date": (all_day_start + timedelta(days=1)).isoformat()},
        "recurrence": ["RRULE:FREQ=WEEKLY"],
        "organizer": {"email": "jane@example.com"},
    }
    with respx.mock() as router:
        router.get(host=CAL, path=EVENTS).mock(
            return_value=httpx.Response(200, json={"items": [active_series, ended_series, all_day_series], "nextSyncToken": "s2"})
        )
        async with app.bus.subscribe() as q:
            res = await mgr.feeds.sync("gcalendar")
            events = source_items(drain(q))
    assert res == {"ok": True, "emitted": 2, "rebaselined": False}
    emitted = {i["id"]: i for b in events for i in b["items"]}
    assert set(emitted) == {"rec1", "rec_day"}
    next_dt = datetime.fromisoformat(emitted["rec1"]["start"])
    assert next_dt >= now - timedelta(hours=1)
    assert next_dt < now + timedelta(days=8)
    assert emitted["rec1"]["recurrence"] == ["RRULE:FREQ=WEEKLY"]
    assert emitted["rec_day"]["start"] >= now.date().isoformat()


async def test_calendar_feed_caps_bare_cancellation_lookups_per_check(app, keychain, monkeypatch):
    """Extra Google requests for bare cancellations are capped per check; the rest wait for the next check (#601)."""
    from sentient.integrations.plugins import gcalendar as gcal_mod

    monkeypatch.setattr(gcal_mod, "MAX_CANCEL_LOOKUPS", 3)
    mgr = app.integrations
    await connect_google(app, keychain, "gcalendar")
    await mgr.feeds.save("gcalendar", cursor="s1")
    now = datetime.now(UTC)
    soon = now + timedelta(hours=4)

    bare = [{"id": f"c{i}", "status": "cancelled", "updated": now.isoformat()} for i in range(1, 8)]
    details = {}
    for i in range(1, 8):
        ev = cal_event(f"c{i}", f"Meeting {i}", created=now, updated=now, start=soon, status="cancelled")
        ev["organizer"] = {"email": "me@example.com", "self": True} if i == 2 else {"email": "jane@example.com"}
        details[f"c{i}"] = ev

    lookup_hits: list[str] = []

    def lookup_handler(request: httpx.Request) -> httpx.Response:
        eid = request.url.path.rsplit("/", 1)[-1]
        lookup_hits.append(eid)
        return httpx.Response(200, json=details[eid])

    with respx.mock() as router:
        router.get(host=CAL, path=EVENTS).mock(
            return_value=httpx.Response(200, json={"items": bare, "nextSyncToken": "s2"})
        )
        router.get(host=CAL, path__regex=rf"^{EVENTS}/c\d+$").mock(side_effect=lookup_handler)
        async with app.bus.subscribe() as q:
            r1 = await mgr.feeds.sync("gcalendar")
            s1_state = await mgr.feeds.state("gcalendar")
            r2 = await mgr.feeds.sync("gcalendar")
            s2_state = await mgr.feeds.state("gcalendar")
            r3 = await mgr.feeds.sync("gcalendar")
            s3_state = await mgr.feeds.state("gcalendar")
            emitted = [i["id"] for b in source_items(drain(q)) for i in b["items"]]

    # Check 1: c1..c3 looked up (c2 is the user's own, and still comes through marked), cursor stays at s1.
    assert r1["emitted"] == 3 and s1_state["cursor"] == "s1"
    # Check 2: c4..c6 looked up (c1..c3 skipped with 0 extra requests), cursor still s1.
    assert r2["emitted"] == 3 and s2_state["cursor"] == "s1"
    # Check 3: c7 looked up, all done -> cursor advances to s2.
    assert r3["emitted"] == 1 and s3_state["cursor"] == "s2"
    assert lookup_hits == ["c1", "c2", "c3", "c4", "c5", "c6", "c7"]
    assert emitted == ["c1", "c2", "c3", "c4", "c5", "c6", "c7"]


async def test_calendar_poll_caps_bare_cancellation_lookups(app, keychain, monkeypatch):
    """Polling caps extra Google GET lookups for bare cancellations; excess ones wait for the next poll (#601)."""
    from sentient.integrations.plugins import gcalendar as gcal_mod

    monkeypatch.setattr(gcal_mod, "MAX_CANCEL_LOOKUPS", 2)
    mgr = app.integrations
    await connect_google(app, keychain, "gcalendar")
    now = datetime.now(UTC)
    soon = now + timedelta(hours=3)
    bare = [{"id": f"p{i}", "status": "cancelled", "updated": now.isoformat()} for i in range(1, 6)]

    lookup_hits: list[str] = []

    def lookup_handler(request: httpx.Request) -> httpx.Response:
        eid = request.url.path.rsplit("/", 1)[-1]
        lookup_hits.append(eid)
        ev = cal_event(eid, f"Event {eid}", created=now, updated=now, start=soon, status="cancelled")
        ev["organizer"] = {"email": "jane@example.com"}
        return httpx.Response(200, json=ev)

    with respx.mock() as router:
        router.get(host=CAL, path=EVENTS).mock(side_effect=[
            httpx.Response(200, json={"items": bare}),
            httpx.Response(200, json={"items": []}),
            httpx.Response(200, json={"items": []}),
        ])
        router.get(host=CAL, path__regex=rf"^{EVENTS}/p\d+$").mock(side_effect=lookup_handler)
        p1 = await mgr.poll_source("gcalendar", None)
        p2 = await mgr.poll_source("gcalendar", None)
        p3 = await mgr.poll_source("gcalendar", None)

    assert lookup_hits == ["p1", "p2", "p3", "p4", "p5"]
    assert [(i["id"], i["summary"]) for i in p1] == [("p1", "Event p1"), ("p2", "Event p2")]
    assert [(i["id"], i["summary"]) for i in p2] == [("p3", "Event p3"), ("p4", "Event p4")]
    assert [(i["id"], i["summary"]) for i in p3] == [("p5", "Event p5")]


async def test_calendar_feed_interrupted_check_does_not_lose_cancellations(app, keychain, monkeypatch):
    """Raw cancel keys are claimed only after delivery, so an interrupted check loses nothing (#601)."""
    from sentient.integrations.plugins import gcalendar as gcal_mod

    monkeypatch.setattr(gcal_mod, "MAX_CANCEL_LOOKUPS", 3)
    mgr = app.integrations
    await connect_google(app, keychain, "gcalendar")
    await mgr.feeds.save("gcalendar", cursor="s1")
    now = datetime.now(UTC)
    soon = now + timedelta(hours=3)
    bare = [{"id": "k1", "status": "cancelled"}, {"id": "k2", "status": "cancelled"}]
    full_k1 = cal_event("k1", "First", created=now, updated=now, start=soon, status="cancelled")
    full_k1["organizer"] = {"email": "jane@example.com"}
    full_k2 = cal_event("k2", "Second", created=now, updated=now, start=soon, status="cancelled")
    full_k2["organizer"] = {"email": "jane@example.com"}

    original_emit = mgr.feeds.emit
    fail_once = True

    async def flaky_emit(*args, **kwargs):
        nonlocal fail_once
        if fail_once:
            fail_once = False
            raise RuntimeError("interrupted before delivery")
        return await original_emit(*args, **kwargs)

    monkeypatch.setattr(mgr.feeds, "emit", flaky_emit)
    with respx.mock() as router:
        router.get(host=CAL, path=EVENTS).mock(
            return_value=httpx.Response(200, json={"items": bare, "nextSyncToken": "s2"})
        )
        router.get(host=CAL, path=f"{EVENTS}/k1").mock(return_value=httpx.Response(200, json=full_k1))
        router.get(host=CAL, path=f"{EVENTS}/k2").mock(return_value=httpx.Response(200, json=full_k2))
        with pytest.raises(RuntimeError, match="interrupted before delivery"):
            await mgr.feeds.sync("gcalendar")
        # Nothing was prematurely claimed; retry delivers both cancellations.
        async with app.bus.subscribe() as q:
            res = await mgr.feeds.sync("gcalendar")
            emitted = [i["id"] for b in source_items(drain(q)) for i in b["items"]]
    assert res == {"ok": True, "emitted": 2, "rebaselined": False}
    assert emitted == ["k1", "k2"]


async def test_calendar_feed_410_resync_drains_deferred_cancellations(app, keychain, monkeypatch):
    """Deferred cancellations survive an HTTP 410 sync-token reset (#601)."""
    from sentient.integrations.plugins import gcalendar as gcal_mod

    monkeypatch.setattr(gcal_mod, "MAX_CANCEL_LOOKUPS", 1)
    mgr = app.integrations
    await connect_google(app, keychain, "gcalendar")
    await mgr.feeds.save("gcalendar", cursor="s1")
    now = datetime.now(UTC)
    soon = now + timedelta(hours=3)
    bare = [{"id": "d1", "status": "cancelled"}, {"id": "d2", "status": "cancelled"}]
    full_d1 = {**cal_event("d1", "One", created=now, updated=now, start=soon, status="cancelled"), "organizer": {"email": "jane@example.com"}}
    full_d2 = {**cal_event("d2", "Two", created=now, updated=now, start=soon, status="cancelled"), "organizer": {"email": "jane@example.com"}}

    def events_handler(request: httpx.Request) -> httpx.Response:
        p = request.url.params
        if "syncToken" not in p:
            return httpx.Response(200, json={"items": [], "nextSyncToken": "fresh"})
        if not hasattr(events_handler, "seen_once"):
            events_handler.seen_once = True  # type: ignore[attr-defined]
            return httpx.Response(200, json={"items": bare, "nextSyncToken": "s2"})
        return httpx.Response(410, json={"error": {"message": "Sync token expired"}})

    with respx.mock() as router:
        router.get(host=CAL, path=EVENTS).mock(side_effect=events_handler)
        router.get(host=CAL, path=f"{EVENTS}/d1").mock(return_value=httpx.Response(200, json=full_d1))
        router.get(host=CAL, path=f"{EVENTS}/d2").mock(return_value=httpx.Response(200, json=full_d2))
        async with app.bus.subscribe() as q:
            r1 = await mgr.feeds.sync("gcalendar")
            r2 = await mgr.feeds.sync("gcalendar")
            emitted = [i["id"] for b in source_items(drain(q)) for i in b["items"]]
    assert r1["emitted"] == 1 and r2["emitted"] == 1 and r2["rebaselined"] is True
    assert emitted == ["d1", "d2"]


async def test_calendar_poll_retains_pending_cancels_until_delivered_and_disconnect_clears(app, keychain, monkeypatch):
    """Poll keeps looked-up cancellations pending until feeds.emit records them, 410 checks seen keys,
    and disconnecting clears pending cancellations (#601)."""
    from sentient.integrations.plugins import gcalendar as gcal_mod

    monkeypatch.setattr(gcal_mod, "MAX_CANCEL_LOOKUPS", 1)
    mgr = app.integrations
    await connect_google(app, keychain, "gcalendar")
    now = datetime.now(UTC)
    soon = now + timedelta(hours=3)
    bare = [{"id": "q1", "status": "cancelled"}, {"id": "q2", "status": "cancelled"}]
    full_q1 = {**cal_event("q1", "First", created=now, updated=now, start=soon, status="cancelled"), "organizer": {"email": "jane@example.com"}}
    full_q2 = {**cal_event("q2", "Second", created=now, updated=now, start=soon, status="cancelled"), "organizer": {"email": "jane@example.com"}}

    original_emit = mgr.feeds.emit
    fail_second = 0

    async def fail_on_second_emit(*args, **kwargs):
        nonlocal fail_second
        fail_second += 1
        if fail_second == 2:
            raise RuntimeError("delivery failed")
        return await original_emit(*args, **kwargs)

    monkeypatch.setattr(mgr.feeds, "emit", fail_on_second_emit)
    with respx.mock() as router:
        router.get(host=CAL, path=EVENTS).mock(side_effect=[
            httpx.Response(200, json={"items": bare}),
            httpx.Response(200, json={"items": []}),
            httpx.Response(200, json={"items": []}),
            httpx.Response(200, json={"items": []}),
        ])
        q1_route = router.get(host=CAL, path=f"{EVENTS}/q1").mock(return_value=httpx.Response(200, json=full_q1))
        q2_route = router.get(host=CAL, path=f"{EVENTS}/q2").mock(return_value=httpx.Response(200, json=full_q2))

        p1 = await mgr.poll_source("gcalendar", None)
        with pytest.raises(RuntimeError, match="delivery failed"):
            await mgr.poll_source("gcalendar", None)
        p3 = await mgr.poll_source("gcalendar", None)
        p4 = await mgr.poll_source("gcalendar", None)

    assert [i["id"] for i in p1] == ["q1"]
    assert [i["id"] for i in p3] == ["q2"]
    assert p4 == []
    assert q1_route.call_count == 1  # dropped via feeds.seen without re-fetching
    assert q2_route.call_count == 2  # retried after failed delivery, then dropped on p4
    assert await gcal_mod._load_pending_cancels(mgr) == []

    # 410 resync skips already-seen pending cancellations without extra Google GETs.
    await mgr.feeds.save("gcalendar", cursor="s1")
    await gcal_mod._save_pending_cancels(mgr, [{"id": "q1", "status": "cancelled", "seen_key": f"q1:cancelled:{full_q1['updated']}"}])
    with respx.mock() as router:
        router.get(host=CAL, path=EVENTS).mock(side_effect=[
            httpx.Response(410, json={"error": {"message": "Sync token expired"}}),
            httpx.Response(200, json={"items": [], "nextSyncToken": "fresh"}),
        ])
        r410 = await mgr.feeds.sync("gcalendar")
    assert r410 == {"ok": True, "emitted": 0, "rebaselined": True}
    assert await gcal_mod._load_pending_cancels(mgr) == []

    # Disconnecting clears pending cancellations so another account never inherits them.
    await gcal_mod._save_pending_cancels(mgr, [{"id": "stale-old-acct", "status": "cancelled"}])
    await mgr.disconnect("gcalendar")
    assert await gcal_mod._load_pending_cancels(mgr) == []


def test_recurring_expansion_dst_rdate_and_local_date():
    """Timed recurrences expand in their named timezone (DST), RDATE-only keeps DTSTART, and all-day uses local date."""
    from zoneinfo import ZoneInfo

    from sentient.integrations.plugins.gcalendar import _with_next_occurrence

    # 1. DST transition: New York 09:00 EST in Jan stays 09:00 EDT (-04:00) in July, not 10:00.
    ny_event = {
        "id": "ny1",
        "start": {"dateTime": "2026-01-05T09:00:00-05:00", "timeZone": "America/New_York"},
        "end": {"dateTime": "2026-01-05T09:30:00-05:00", "timeZone": "America/New_York"},
        "recurrence": ["RRULE:FREQ=WEEKLY;UNTIL=20260801T000000Z"],
    }
    resolved, ended = _with_next_occurrence(ny_event, datetime(2026, 7, 1, 12, 0, tzinfo=UTC))
    assert not ended
    assert resolved["start"]["dateTime"] == "2026-07-06T09:00:00-04:00"
    assert resolved["end"]["dateTime"] == "2026-07-06T09:30:00-04:00"
    assert resolved["_series_start"] == "2026-01-05T09:00:00-05:00"

    # 2. RDATE-only set includes DTSTART before DTSTART has started, while EXDATE still excludes it.
    rdate_event = {
        "id": "rd1",
        "start": {"dateTime": "2026-12-28T09:00:00Z"},
        "end": {"dateTime": "2026-12-28T10:00:00Z"},
        "recurrence": ["RDATE:20261230T090000Z"],
    }
    resolved, ended = _with_next_occurrence(rdate_event, datetime(2026, 12, 28, 8, 0, tzinfo=UTC))
    assert not ended and resolved["start"]["dateTime"].startswith("2026-12-28T09:00:00")

    rdate_excluded = {**rdate_event, "recurrence": ["RDATE:20261230T090000Z", "EXDATE:20261228T090000Z"]}
    resolved, ended = _with_next_occurrence(rdate_excluded, datetime(2026, 12, 28, 8, 0, tzinfo=UTC))
    assert not ended and resolved["start"]["dateTime"].startswith("2026-12-30T09:00:00")

    # 3. All-day weekly Sunday series at 2026-12-28T01:00Z is still Sunday Dec 27 in New York.
    sunday_all_day = {
        "id": "ad1",
        "start": {"date": "2026-12-06"},
        "end": {"date": "2026-12-07"},
        "recurrence": ["RRULE:FREQ=WEEKLY"],
    }
    resolved, ended = _with_next_occurrence(
        sunday_all_day, datetime(2026, 12, 28, 1, 0, tzinfo=UTC), cal_tz=ZoneInfo("America/New_York")
    )
    assert not ended and resolved["start"]["date"] == "2026-12-27"

    # 4. EXDATE with TZID (same zone or different zone) skips the excluded date instead of falling back to start.
    exdate_same_zone = {
        "id": "ny-ex1",
        "start": {"dateTime": "2026-01-05T09:00:00-05:00", "timeZone": "America/New_York"},
        "end": {"dateTime": "2026-01-05T09:30:00-05:00", "timeZone": "America/New_York"},
        "recurrence": ["RRULE:FREQ=WEEKLY", "EXDATE;TZID=America/New_York:20260112T090000"],
    }
    resolved, ended = _with_next_occurrence(exdate_same_zone, datetime(2026, 1, 5, 15, 0, tzinfo=UTC))
    assert not ended and resolved["start"]["dateTime"] == "2026-01-19T09:00:00-05:00"

    exdate_other_zone = {
        **exdate_same_zone,
        "recurrence": ["RRULE:FREQ=WEEKLY", "EXDATE;TZID=America/Los_Angeles:20260112T060000"],
    }
    resolved, ended = _with_next_occurrence(exdate_other_zone, datetime(2026, 1, 5, 15, 0, tzinfo=UTC))
    assert not ended and resolved["start"]["dateTime"] == "2026-01-19T09:00:00-05:00"

    # 5. normalize_event keeps Google's originalStartTime (dateTime and all-day date) for recurring exceptions (#635).
    from sentient.integrations.plugins.gcalendar import normalize_event

    moved_inst = normalize_event({
        "id": "standup_20270104T100000Z", "summary": "Standup", "status": "confirmed",
        "recurringEventId": "standup",
        "originalStartTime": {"dateTime": "2027-01-04T10:00:00Z"},
        "start": {"dateTime": "2027-01-04T14:00:00Z"}, "end": {"dateTime": "2027-01-04T14:30:00Z"},
    })
    assert moved_inst["recurring_event_id"] == "standup"
    assert moved_inst["original_start"] == "2027-01-04T10:00:00Z"

    all_day_inst = normalize_event({
        "id": "offsite_20270104", "summary": "Offsite", "status": "cancelled",
        "recurringEventId": "offsite",
        "originalStartTime": {"date": "2027-01-04"},
    })
    assert all_day_inst["recurring_event_id"] == "offsite"
    assert all_day_inst["original_start"] == "2027-01-04"


# ----------------------------------------------------------------------------- poll + feed dedupe
async def test_poll_and_feed_never_emit_the_same_item_twice(app, keychain):
    mgr = app.integrations
    await connect_google(app, keychain, "gmail")
    await mgr.feeds.save("gmail", cursor="100")
    with respx.mock() as router:
        router.get(host=GMAIL, path=MSG_PATH).mock(side_effect=[
            httpx.Response(200, json={"messages": [{"id": "m1"}]}),
            httpx.Response(200, json={"messages": [{"id": "m1"}, {"id": "m2"}]}),
        ])
        router.get(host=GMAIL, path=f"{MSG_PATH}/m1").mock(return_value=httpx.Response(200, json=gmail_message(
            "m1", "Jane <jane@y.com>", "Lunch", "Lunch?")))
        router.get(host=GMAIL, path=f"{MSG_PATH}/m2").mock(return_value=httpx.Response(200, json=gmail_message(
            "m2", "Ravi <ravi@z.com>", "Invoice", "Attached.")))
        router.get(host=GMAIL, path=HISTORY).mock(return_value=httpx.Response(200, json={
            "historyId": "101", "history": [added(("m1", ["INBOX"]), ("m2", ["INBOX"]))]}))
        async with app.bus.subscribe() as q:
            polled = await mgr.poll_source("gmail", "2026-09-15T08:00:00+00:00")
            fed = await mgr.feeds.sync("gmail")
            # forget the legacy per-poll list so only the shared seen record can stop a repeat
            await app.store.execute("DELETE FROM integration_poll_state WHERE source = 'gmail'")
            again = await mgr.poll_source("gmail", "2026-09-15T08:00:00+00:00")
            events = drain(q)
    assert [i["id"] for i in polled] == ["m1"] and "_key" not in polled[0]
    assert fed["emitted"] == 1
    assert again == []
    assert [(b["origin"], [i["id"] for i in b["items"]]) for b in source_items(events)] == [("poll", ["m1"]), ("feed", ["m2"])]
    rows = await app.store.fetchall("SELECT item_key, origin FROM integration_seen WHERE source = 'gmail'")
    assert {r["item_key"]: r["origin"] for r in rows} == {"m1": "poll", "m2": "feed"}


async def test_emit_items_rejects_unknown_origin_and_skips_items_without_id(app):
    mgr = app.integrations
    with pytest.raises(ValueError):
        await mgr.emit_items("webhook", "carrier-pigeon", [{"id": "x"}])
    async with app.bus.subscribe() as q:
        out = await mgr.emit_items("webhook", "webhook", [{"body": "no id"}, {"id": "a"}, {"id": "a"}], event="h1")
        events = drain(q)
    assert out == [{"id": "a"}]
    assert source_items(events) == [{"source": "webhook", "event": "h1", "origin": "webhook", "items": [{"id": "a"}]}]


# ----------------------------------------------------------------------------- backoff, status, feed_active
async def test_feed_failure_backoff_and_readable_error(app, keychain):
    mgr = app.integrations
    app.config.integrations.fast_sync_seconds = 60
    await connect_google(app, keychain, "gmail")
    await mgr.feeds.save("gmail", cursor="100")
    with respx.mock() as router:
        route = router.get(host=GMAIL, path=HISTORY).mock(
            return_value=httpx.Response(500, json={"error": {"message": "Backend Error"}}))
        r1 = await mgr.feeds.sync("gmail")
        r2 = await mgr.feeds.sync("gmail")
        calls = route.call_count
        assert await mgr.sync_feeds_now() == 0  # still waiting out the backoff: no request
        assert route.call_count == calls
    assert r1["ok"] is False and r1["error"] == "Gmail couldn't be checked (HTTP 500: Backend Error)."
    assert (r1["retry_in_s"], r2["retry_in_s"], r2["failures"]) == (60, 120, 2)
    state = await mgr.poll_state("gmail")
    assert state["feed"]["last_error"] == r1["error"] and state["feed"]["failures"] == 2
    assert state["feed"]["next_attempt_at"] > datetime.now(UTC).isoformat()
    st = await mgr.feeds.state("gmail")
    assert st["cursor"] == "100"  # a failure never moves the cursor
    assert feeds_mod.backoff_seconds(20, 60) == feeds_mod.BACKOFF_MAX_S
    with respx.mock() as router:
        router.get(host=GMAIL, path=HISTORY).mock(side_effect=httpx.ConnectError("offline"))
        r3 = await mgr.feeds.sync("gmail")
    assert r3["error"] == "Couldn't reach Gmail (ConnectError). Check the internet connection."


async def test_feed_active_and_status(app, keychain, monkeypatch):
    mgr = app.integrations
    monkeypatch.setattr(feeds_mod, "INITIAL_DELAY_S", 3600)  # the loop exists but never syncs in this test
    assert mgr.feed_active("gmail") is False  # not connected
    await connect_google(app, keychain, "gmail")
    assert mgr.feed_active("gmail") is False  # change feeds not running (background off)
    mgr.feeds.start_loop()
    try:
        assert mgr.feed_active("gmail") is True
        assert mgr.feed_active("gcalendar") is False and mgr.feed_active("weather") is False
        assert mgr.feed_active("email_imap") is False and mgr.feed_active("nope") is False
        app.config.integrations.fast_sync_seconds = 0
        assert mgr.feed_active("gmail") is False
        app.config.integrations.fast_sync_seconds = 60
        for _ in range(feeds_mod.ACTIVE_MAX_FAILURES):
            await mgr.feeds.record_failure("gmail", IntegrationError("Gmail is down."))
        assert mgr.feed_active("gmail") is False  # proactivity falls back to polling
        await mgr.feeds.record_success("gmail", cursor="7")
        assert mgr.feed_active("gmail") is True
        status = {s["source"]: s for s in await mgr.feed_status()}
        assert set(status) == {"gmail", "gcalendar", "email_imap", "home_assistant"}
        g = status["gmail"]
        assert (g["status"], g["kind"], g["active"], g["connected"]) == ("ok", "gmail_history", True, True)
        assert status["gcalendar"]["status"] == "disconnected" and status["email_imap"]["kind"] == "imap_idle"
    finally:
        await mgr.feeds.stop()
    assert mgr.feed_active("gmail") is False
    await mgr.disconnect("gmail")
    assert (await mgr.feeds.state("gmail"))["cursor"] is None


def test_feed_routes(config, isolated_home, monkeypatch, keychain):
    from fastapi.testclient import TestClient

    from sentient.app import SentientApp
    from sentient.gateway.app import create_app
    from tests.conftest import FakeProvider

    monkeypatch.setenv("SENTIENT_GATEWAY_TOKEN", "feed-token")
    core = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "feeds.db", enable_background=False)
    with TestClient(create_app(core)) as client:
        client.headers["Authorization"] = "Bearer feed-token"
        rows = client.get("/api/integrations/feeds").json()
        assert {r["source"] for r in rows} == {"gmail", "gcalendar", "email_imap", "home_assistant"}
        assert client.post("/api/integrations/feeds/gmail/sync").json() == {"ok": False, "skipped": "not connected",
                                                                             "emitted": 0}
        assert client.post("/api/integrations/feeds/weather/sync").status_code == 404
        assert client.get("/api/integrations/feeds", headers={"Authorization": "Bearer nope"}).status_code == 401


# ----------------------------------------------------------------------------- tasks by email (#159)
async def test_gmail_feed_lets_mail_to_the_sentient_address_through(app, keychain):
    """Mail the user sends to their own Sentient address is SENT and INBOX both; the feed lets only that through,
    with the headers the sender check reads, and marks mail in the watched label."""
    mgr = app.integrations
    await connect_google(app, keychain, "gmail")
    app.config.tasks.email.enabled = True
    app.config.tasks.email.address = "me+sentient@example.com"
    app.config.tasks.email.label = "Sentient"
    from sentient.integrations.plugins import gmail as gmail_mod

    gmail_mod._inbox_label_cache.clear()
    to_sentient = gmail_message("s1", "Me <me@example.com>", "Fwd: Offsite", "Find a time", labels=("SENT", "INBOX"))
    to_sentient["payload"]["headers"] += [
        {"name": "To", "value": "me+sentient@example.com"}, {"name": "Delivered-To", "value": "me+sentient@example.com"},
        {"name": "Authentication-Results", "value": "mx.google.com; dmarc=pass"},
        {"name": "Authentication-Results", "value": "other.example; spf=pass"},
        {"name": "Message-ID", "value": "<s1@example.com>"}]
    to_sentient["payload"]["headers"] = [h for h in to_sentient["payload"]["headers"]
                                         if not (h["name"] == "To" and h["value"] == "me@example.com")]
    sent_elsewhere = gmail_message("s2", "Me <me@example.com>", "Hi", "Hello", labels=("SENT", "INBOX"))
    labelled = gmail_message("l1", "Arjun <arjun@example.com>", "Notes", "See notes", labels=("INBOX", "Label_7"))
    with respx.mock() as router:
        router.get(host=GMAIL, path=HISTORY).mock(return_value=httpx.Response(200, json={
            "historyId": "110", "history": [{"id": "101", **added(("s1", ["SENT", "INBOX"]), ("s2", ["SENT", "INBOX"]),
                                                                  ("l1", ["INBOX", "Label_7"]))}]}))
        router.get(host=GMAIL, path="/gmail/v1/users/me/labels").mock(return_value=httpx.Response(200, json={
            "labels": [{"id": "Label_7", "name": "Sentient"}, {"id": "INBOX", "name": "INBOX"}]}))
        for msg in (to_sentient, sent_elsewhere, labelled):
            router.get(host=GMAIL, path=f"{MSG_PATH}/{msg['id']}").mock(return_value=httpx.Response(200, json=msg))
        await mgr.feeds.save("gmail", cursor="100")
        async with app.bus.subscribe() as q:
            res = await mgr.feeds.sync("gmail")
            events = drain(q)
    assert res["emitted"] == 2
    items = {i["id"]: i for b in source_items(events) for i in b["items"]}
    assert set(items) == {"s1", "l1"}  # the user's own mail to someone else stays out
    s1 = items["s1"]
    assert s1["message_id"] == "<s1@example.com>" and s1["sender_email"] == "me@example.com"
    assert s1["headers"]["delivered-to"] == "me+sentient@example.com"
    assert s1["headers"]["authentication-results"] == "mx.google.com; dmarc=pass | other.example; spf=pass"
    assert items["l1"]["label_names"] == ["Sentient"]


async def test_a_waiting_cancellation_keeps_which_date_of_which_series_it_was(app):
    """Its lookup can still fail at the next check, and check-ins need these to leave that date out (#635)."""
    from sentient.integrations.plugins import gcalendar as gcal_mod

    slot = {"dateTime": "2027-01-04T10:00:00Z"}
    bare = {"id": "standup_20270104T100000Z", "status": "cancelled", "recurringEventId": "standup", "originalStartTime": slot}
    await gcal_mod._save_pending_cancels(app.integrations, [bare])
    [waiting] = await gcal_mod._load_pending_cancels(app.integrations)
    item = gcal_mod.normalize_event(waiting)
    assert (item["recurring_event_id"], item["original_start"]) == ("standup", slot["dateTime"])
