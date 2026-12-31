"""Google Calendar over the REST API."""

from __future__ import annotations

import contextlib
import json
import re
from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import httpx
from dateutil.rrule import rrulestr

from sentient.integrations.base import FeedBatch, IntegrationError, itool, manager_from
from sentient.integrations.common import event_blocked
from sentient.integrations.google import gapi
from sentient.integrations.plugins._google_base import GooglePlugin
from sentient.tools.base import Risk, ToolContext
from sentient.tools.builtin.time_tool import resolve_tz

if TYPE_CHECKING:  # pragma: no cover
    from sentient.integrations.service import IntegrationManager

API = "https://www.googleapis.com/calendar/v3"
PID = "gcalendar"


def _tz(ctx_or_mgr: Any, override: str | None = None) -> Any:
    cfg = ctx_or_mgr.app.config if hasattr(ctx_or_mgr, "app") else manager_from(ctx_or_mgr).app.config
    if override:
        try:
            return ZoneInfo(override)
        except Exception:
            pass
    return resolve_tz(cfg.assistant.timezone) or UTC


def _tz_name(tz: Any) -> str:
    return getattr(tz, "key", None) or "UTC"


def parse_when(value: str, tz: Any) -> tuple[datetime | None, date | None]:
    """'2026-09-16' -> (None, date); '2026-09-16T10:00' / with offset -> (aware datetime, None)."""
    v = value.strip().replace("Z", "+00:00")
    if len(v) == 10:
        return None, date.fromisoformat(v)
    try:
        dt = datetime.fromisoformat(v.replace(" ", "T"))
    except ValueError as exc:
        raise IntegrationError(f"'{value}' isn't a date/time I understand. Use ISO format like 2026-09-16T15:00.") from exc
    return (dt if dt.tzinfo else dt.replace(tzinfo=tz)), None


def rfc3339(value: str | None, tz: Any, *, end_of_day: bool = False) -> str | None:
    if not value:
        return None
    dt, d = parse_when(value, tz)
    if d is not None:
        dt = datetime.combine(d, time.max if end_of_day else time.min, tz)
    assert dt is not None
    return dt.isoformat()


def normalize_event(e: dict) -> dict:
    start = e.get("start") or {}
    end = e.get("end") or {}
    orig_start = e.get("originalStartTime") or {}
    return {
        "id": e.get("id"),
        "summary": e.get("summary") or "(no title)",
        "description": e.get("description") or "",
        "start": start.get("dateTime") or start.get("date"),
        "end": end.get("dateTime") or end.get("date"),
        "all_day": "date" in start and "dateTime" not in start,
        "location": e.get("location"),
        "attendees": [a.get("email") for a in e.get("attendees") or [] if a.get("email")],
        "organizer_email": (e.get("organizer") or {}).get("email"),
        "url": e.get("htmlLink"),
        "status": e.get("status"),
        "created": e.get("created"),
        "updated": e.get("updated"),
        "meet_link": e.get("hangoutLink"),
        "recurring_event_id": e.get("recurringEventId"),
        "original_start": orig_start.get("dateTime") or orig_start.get("date"),
        "recurrence": list(e["recurrence"]) if e.get("recurrence") else None,
        "series_start": e.get("_series_start"),
        "series_end": e.get("_series_end"),
    }


async def _list(ctx: ToolContext | None, mgr: IntegrationManager, calendar_id: str, params: dict) -> list[dict]:
    res = await gapi(ctx, PID, "GET", f"{API}/calendars/{quote(calendar_id, safe='@')}/events", params=params, mgr=mgr)
    return [normalize_event(e) for e in res.get("items") or [] if e.get("status") != "cancelled"]


def _time_body(start: str, end: str | None, duration_minutes: int, all_day: bool, tz: Any) -> dict:
    s_dt, s_d = parse_when(start, tz)
    if all_day or s_d is not None:
        s_day = s_d or (s_dt.date() if s_dt else None)
        assert s_day is not None
        if end:
            e_dt, e_d = parse_when(end, tz)
            e_day = (e_d or (e_dt.date() if e_dt else s_day)) + timedelta(days=1 if e_d is None else 0)
            e_day = max(e_day, s_day + timedelta(days=1))
        else:
            e_day = s_day + timedelta(days=1)
        return {"start": {"date": s_day.isoformat()}, "end": {"date": e_day.isoformat()}}
    assert s_dt is not None
    if end:
        e_dt, e_d = parse_when(end, tz)
        e_dt = e_dt or datetime.combine(e_d, time.min, tz)  # type: ignore[arg-type]
    else:
        e_dt = s_dt + timedelta(minutes=max(5, int(duration_minutes or 60)))
    if e_dt <= s_dt:
        raise IntegrationError("The event must end after it starts.")
    name = _tz_name(tz)
    return {"start": {"dateTime": s_dt.isoformat(), "timeZone": name}, "end": {"dateTime": e_dt.isoformat(), "timeZone": name}}


# ---------------------------------------------------------------------------- tools
@itool(PID, "gcal_list_events")
async def gcal_list_events(ctx: ToolContext, time_min: str | None = None, time_max: str | None = None,
                           query: str | None = None, calendar_id: str = "primary", max_results: int = 25) -> dict:
    """List or search calendar events in a time range. Dates like "2026-09-16" or "2026-09-16T09:00" (user's timezone).
    Defaults: from now to 7 days ahead; with only time_min, 30 days after it. `query` searches titles, descriptions, places, attendees."""
    mgr = manager_from(ctx)
    tz = _tz(mgr)
    now = datetime.now(tz)
    t_min = rfc3339(time_min, tz) or now.isoformat()
    if time_max:
        t_max = rfc3339(time_max, tz, end_of_day=True)
    else:
        base = datetime.fromisoformat(t_min)
        t_max = (base + timedelta(days=30 if time_min else 7)).isoformat()
    params: dict[str, Any] = {"timeMin": t_min, "timeMax": t_max, "singleEvents": "true", "orderBy": "startTime",
                              "maxResults": max(1, min(int(max_results or 25), 250))}
    if query:
        params["q"] = query
    items = await _list(ctx, mgr, calendar_id, params)
    kept = await mgr.filter_items(PID, items, "event")
    out: dict[str, Any] = {"time_min": t_min, "time_max": t_max, "timezone": _tz_name(tz), "count": len(kept), "events": kept}
    if len(kept) < len(items):
        out["hidden_by_privacy_filters"] = len(items) - len(kept)
    return out


def invites_others(arguments: dict, ctx: Any) -> bool:
    """True when a new event puts people other than the calendar's owner on it (or emails them): they see its
    details, so after outside content it asks first (ADR 0018)."""
    owner = str(arguments.get("calendar_id") or "").strip().lower()
    guests = [str(a or "").strip().lower() for a in arguments.get("attendees") or []]
    return any(g and g != owner for g in guests) or bool(arguments.get("send_updates"))


async def event_exists(arguments: dict, result: Any, ctx: ToolContext) -> dict | None:
    """Read a new event back (#165): it is on the calendar and not cancelled. None when the result names no event."""
    eid = ((result.get("event") or {}) if isinstance(result, dict) else {}).get("id")
    if not eid:
        return None
    cal = quote(str((arguments or {}).get("calendar_id") or "primary"), safe="@")
    try:
        event = await gapi(ctx, PID, "GET", f"{API}/calendars/{cal}/events/{eid}")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (404, 410):
            return {"ok": False, "detail": "the event isn't on your Google Calendar"}
        raise
    if event.get("status") == "cancelled":
        return {"ok": False, "detail": "the event on your Google Calendar is cancelled"}
    return {"ok": True}


@itool(PID, "gcal_create_event", risk=Risk.write, exfiltrates=invites_others, outcome="event", verify=event_exists)
async def gcal_create_event(ctx: ToolContext, summary: str, start: str, end: str | None = None,
                            duration_minutes: int = 60, description: str | None = None, location: str | None = None,
                            attendees: list[str] | None = None, all_day: bool = False, add_meet_link: bool = False,
                            send_invites: bool = False, calendar_id: str = "primary") -> dict:
    """Create a calendar event. `start`/`end` like "2026-09-16T15:00" in the user's timezone (or a date for all-day).
    Without `end`, lasts `duration_minutes`. Guests only get email invitations when send_invites=true."""
    tz = _tz(ctx)
    body: dict[str, Any] = {"summary": summary, **_time_body(start, end, duration_minutes, all_day, tz)}
    if description:
        body["description"] = description
    if location:
        body["location"] = location
    if attendees:
        body["attendees"] = [{"email": a.strip()} for a in attendees if a.strip()]
    params: dict[str, Any] = {"sendUpdates": "all" if send_invites else "none"}
    if add_meet_link:
        body["conferenceData"] = {"createRequest": {"requestId": f"sentient-{datetime.now(UTC).timestamp()}",
                                                    "conferenceSolutionKey": {"type": "hangoutsMeet"}}}
        params["conferenceDataVersion"] = 1
    res = await gapi(ctx, PID, "POST", f"{API}/calendars/{quote(calendar_id, safe='@')}/events", params=params, json=body)
    return {"created": True, "event": normalize_event(res)}


# an event's existing guests see every change even when the call names no attendees, and checking who they are
# would take a request, so after outside content any update asks (ADR 0018)
@itool(PID, "gcal_update_event", risk=Risk.write, exfiltrates=True)
async def gcal_update_event(ctx: ToolContext, event_id: str, summary: str | None = None, start: str | None = None,
                            end: str | None = None, description: str | None = None, location: str | None = None,
                            attendees: list[str] | None = None, send_updates: bool = False,
                            calendar_id: str = "primary") -> dict:
    """Change an existing event (only the fields you pass). Moving `start` without `end` keeps the event's length."""
    tz = _tz(ctx)
    path = f"{API}/calendars/{quote(calendar_id, safe='@')}/events/{event_id}"
    body: dict[str, Any] = {}
    if summary is not None:
        body["summary"] = summary
    if description is not None:
        body["description"] = description
    if location is not None:
        body["location"] = location
    if attendees is not None:
        body["attendees"] = [{"email": a.strip()} for a in attendees if a.strip()]
    if start is not None:
        current = await gapi(ctx, PID, "GET", path)
        cur = normalize_event(current)
        duration = 60
        if cur["start"] and cur["end"] and not cur["all_day"]:
            duration = int((datetime.fromisoformat(cur["end"]) - datetime.fromisoformat(cur["start"])).total_seconds() // 60)
        body.update(_time_body(start, end, duration, cur["all_day"] and len(start.strip()) == 10, tz))
    elif end is not None:
        e_dt, e_d = parse_when(end, tz)
        body["end"] = {"date": e_d.isoformat()} if e_d else {"dateTime": e_dt.isoformat(), "timeZone": _tz_name(tz)}  # type: ignore[union-attr]
    if not body:
        raise IntegrationError("Nothing to change: pass at least one field.")
    res = await gapi(ctx, PID, "PATCH", path, params={"sendUpdates": "all" if send_updates else "none"}, json=body)
    return {"updated": True, "event": normalize_event(res)}


@itool(PID, "gcal_delete_event", risk=Risk.send)
async def gcal_delete_event(ctx: ToolContext, event_id: str, notify_guests: bool = False,
                            calendar_id: str = "primary") -> dict:
    """Delete a calendar event."""
    await gapi(ctx, PID, "DELETE", f"{API}/calendars/{quote(calendar_id, safe='@')}/events/{event_id}",
               params={"sendUpdates": "all" if notify_guests else "none"})
    return {"deleted": True, "event_id": event_id}


@itool(PID, "gcal_quick_add", risk=Risk.write, outcome="event", verify=event_exists)
async def gcal_quick_add(ctx: ToolContext, text: str, calendar_id: str = "primary") -> dict:
    """Create an event from a short sentence, e.g. "Lunch with Priya at Cafe Mocha tomorrow 1pm"."""
    res = await gapi(ctx, PID, "POST", f"{API}/calendars/{quote(calendar_id, safe='@')}/events/quickAdd",
                     params={"text": text, "sendUpdates": "none"})
    return {"created": True, "event": normalize_event(res)}


def free_slots(busy: list[tuple[datetime, datetime]], start: datetime, end: datetime, duration: timedelta,
               work_start: time, work_end: time, tz: Any, limit: int = 20) -> list[dict]:
    slots: list[dict] = []
    busy = sorted(busy)
    day = start.astimezone(tz).date()
    while datetime.combine(day, time.min, tz) < end and len(slots) < limit:
        w0 = max(datetime.combine(day, work_start, tz), start)
        w1 = min(datetime.combine(day, work_end, tz), end)
        cursor = w0
        for b0, b1 in busy:
            if b1 <= cursor or b0 >= w1:
                continue
            if b0 - cursor >= duration:
                slots.append({"start": cursor.isoformat(), "end": b0.isoformat()})
            cursor = max(cursor, b1)
        if w1 - cursor >= duration:
            slots.append({"start": cursor.isoformat(), "end": w1.isoformat()})
        day += timedelta(days=1)
    return slots[:limit]


@itool(PID, "gcal_find_free_slots")
async def gcal_find_free_slots(ctx: ToolContext, time_min: str | None = None, time_max: str | None = None,
                               duration_minutes: int = 30, work_start: str = "09:00", work_end: str = "18:00",
                               calendar_ids: list[str] | None = None) -> dict:
    """Find free time slots of at least `duration_minutes` within working hours (default next 7 days, 09:00-18:00,
    user's timezone). Also returns the busy blocks. Pass other people's calendar_ids (emails) to find a shared gap."""
    mgr = manager_from(ctx)
    tz = _tz(mgr)
    start = datetime.fromisoformat(rfc3339(time_min, tz) or datetime.now(tz).isoformat())
    end = datetime.fromisoformat(rfc3339(time_max, tz, end_of_day=True) or (start + timedelta(days=7)).isoformat())
    ids = calendar_ids or ["primary"]
    res = await gapi(ctx, PID, "POST", f"{API}/freeBusy", json={
        "timeMin": start.isoformat(), "timeMax": end.isoformat(), "timeZone": _tz_name(tz),
        "items": [{"id": i} for i in ids]})
    busy: list[tuple[datetime, datetime]] = []
    errors = {}
    for cid, cal in (res.get("calendars") or {}).items():
        if cal.get("errors"):
            errors[cid] = cal["errors"][0].get("reason")
        for b in cal.get("busy") or []:
            busy.append((datetime.fromisoformat(b["start"].replace("Z", "+00:00")),
                         datetime.fromisoformat(b["end"].replace("Z", "+00:00"))))
    try:
        ws, we = time.fromisoformat(work_start), time.fromisoformat(work_end)
    except ValueError as exc:
        raise IntegrationError("work_start and work_end must look like 09:00 and 18:00.") from exc
    slots = free_slots(busy, start, end, timedelta(minutes=max(5, int(duration_minutes or 30))), ws, we, tz)
    out: dict[str, Any] = {"timezone": _tz_name(tz), "free_slots": slots,
                           "busy": [{"start": b0.astimezone(tz).isoformat(), "end": b1.astimezone(tz).isoformat()} for b0, b1 in sorted(busy)]}
    if errors:
        out["calendar_errors"] = errors
    return out


@itool(PID, "gcal_list_calendars")
async def gcal_list_calendars(ctx: ToolContext) -> dict:
    """List the calendars the user can see (ids for other calendar tools)."""
    res = await gapi(ctx, PID, "GET", f"{API}/users/me/calendarList")
    return {"calendars": [{"id": c.get("id"), "name": c.get("summary"), "primary": bool(c.get("primary")),
                           "access": c.get("accessRole")} for c in res.get("items") or []]}


# ---------------------------------------------------------------------------- change feed (sync tokens)
NEW_EVENT_WINDOW = timedelta(minutes=2)
FEED_PAGES = 20
CANCELLED_EVENT = "cancelled_event"  # for proactivity; triggered tasks only see it when they name it
FULL_SYNC_PAGES = 40
MAX_CANCEL_LOOKUPS = 10  # max extra Google GET requests per check for bare cancelled events
PENDING_CANCELS_META = "gcalendar.pending_cancels"
_UNPARSEABLE_RRULE = object()


def _ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or "T" not in value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def event_kind(e: dict) -> str:
    """``new_event`` when the event was created just now, else ``updated_event``."""
    created, updated = _ts(e.get("created")), _ts(e.get("updated"))
    if created and updated and updated - created > NEW_EVENT_WINDOW:
        return "updated_event"
    return "new_event"


def _ended(e: dict, now: datetime, tz: Any = UTC) -> bool:
    end = e.get("end") or {}
    if end.get("dateTime"):
        dt = _ts(end["dateTime"])
        return dt is not None and dt < now
    if end.get("date"):
        try:
            return date.fromisoformat(end["date"]) <= now.astimezone(tz).date()  # all-day end dates are exclusive
        except ValueError:
            return False
    return False


def _event_zone(tz_name: Any) -> ZoneInfo | None:
    if isinstance(tz_name, str) and tz_name.strip():
        with contextlib.suppress(Exception):
            return ZoneInfo(tz_name.strip())
    return None


_UTC_RRULE_TS_RE = re.compile(r"\b(\d{8}T\d{6})Z\b")
_LOCAL_RRULE_TS_RE = re.compile(r"\b(\d{8}T\d{6})\b(?!Z)")


def _localize_rrule_timestamps(rules_text: str, zone: ZoneInfo) -> str:
    """Convert UTC ``YYYYMMDDTHHMMSSZ`` stamps and ``TZID``-qualified EXDATE/RDATE lines into naive wall times in ``zone``."""
    out_lines: list[str] = []
    for line in rules_text.splitlines():
        if ":" in line:
            head, vals = line.split(":", 1)
            parts = head.split(";")
            tzid: str | None = None
            kept_parts: list[str] = []
            for idx, part in enumerate(parts):
                if idx > 0 and part.upper().startswith("TZID="):
                    tzid = part.split("=", 1)[1].strip().strip('"')
                else:
                    kept_parts.append(part)
            if tzid is not None:
                src_zone = _event_zone(tzid)
                if src_zone is not None:
                    if src_zone != zone:
                        def _conv_tz(m: re.Match[str], _src: ZoneInfo = src_zone) -> str:
                            dt = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=_src).astimezone(zone)
                            return dt.strftime("%Y%m%dT%H%M%S")

                        vals = _LOCAL_RRULE_TS_RE.sub(_conv_tz, vals)
                    line = f"{';'.join(kept_parts)}:{vals}"
        out_lines.append(line)

    def _conv_utc(m: re.Match[str]) -> str:
        dt = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=UTC).astimezone(zone)
        return dt.strftime("%Y%m%dT%H%M%S")

    return _UTC_RRULE_TS_RE.sub(_conv_utc, "\n".join(out_lines))


def _eval_rrule_set(rules_text: str, dtstart: datetime, cutoff: datetime) -> datetime | None:
    rset = rrulestr(rules_text, dtstart=dtstart, forceset=True)
    # RFC 5545: DTSTART is always the first occurrence; rrulestr omits it for RDATE-only sets (EXDATE still applies).
    if not getattr(rset, "_rrule", None):
        rset.rdate(dtstart)
    return rset.after(cutoff, inc=True)


def _parse_rrule(rules_text: str, dtstart: datetime, cutoff: datetime) -> datetime | object | None:
    """Evaluate ``rrulestr`` against ``dtstart`` and return the next occurrence >= ``cutoff``."""
    try:
        return _eval_rrule_set(rules_text, dtstart, cutoff)
    except ValueError:
        # Handle naive vs aware UNTIL/EXDATE mismatch by retrying with the opposite tz awareness.
        try:
            if dtstart.tzinfo is not None:
                alt_start = dtstart.astimezone(UTC).replace(tzinfo=None)
                alt_cutoff = cutoff.astimezone(UTC).replace(tzinfo=None)
                nxt = _eval_rrule_set(rules_text, alt_start, alt_cutoff)
                return nxt.replace(tzinfo=UTC).astimezone(dtstart.tzinfo) if nxt is not None else None
            alt_start = dtstart.replace(tzinfo=UTC)
            alt_cutoff = cutoff.replace(tzinfo=UTC)
            nxt = _eval_rrule_set(rules_text, alt_start, alt_cutoff)
            return nxt.replace(tzinfo=None) if nxt is not None else None
        except Exception:
            return _UNPARSEABLE_RRULE
    except Exception:
        return _UNPARSEABLE_RRULE


def _next_occurrence(e: dict, now: datetime, cal_tz: Any = UTC) -> tuple[dict, dict] | object | None:
    """Return ``(start_dict, end_dict)`` for the next upcoming (or in-progress) occurrence of a recurring event,
    ``None`` when the series has finished, or ``_UNPARSEABLE_RRULE`` when the rule cannot be parsed."""
    recurrence = e.get("recurrence")
    if not isinstance(recurrence, list) or not recurrence:
        return None
    rules_text = "\n".join(str(r) for r in recurrence if r)
    if not rules_text:
        return None
    start = e.get("start") or {}
    end = e.get("end") or {}
    if start.get("dateTime"):
        start_dt = _ts(start["dateTime"])
        if start_dt is None:
            return _UNPARSEABLE_RRULE
        end_dt = _ts(end.get("dateTime")) or (start_dt + timedelta(hours=1))
        duration = max(timedelta(0), end_dt - start_dt)
        zone = _event_zone(start.get("timeZone"))
        if zone is not None:
            # Expand in the event's named IANA timezone so wall-clock time tracks DST transitions.
            local_start = start_dt.astimezone(zone)
            naive_start = local_start.replace(tzinfo=None)
            naive_cutoff = (now - duration).astimezone(zone).replace(tzinfo=None)
            local_rules = _localize_rrule_timestamps(rules_text, zone)
            nxt = _parse_rrule(local_rules, naive_start, naive_cutoff)
            if nxt is _UNPARSEABLE_RRULE or nxt is None:
                return nxt
            assert isinstance(nxt, datetime)
            nxt_aware = nxt.replace(tzinfo=zone) if nxt.tzinfo is None else nxt.astimezone(zone)
            end_aware = (nxt_aware + duration).astimezone(zone)
            tz_meta = {"timeZone": start["timeZone"]}
            end_tz_meta = {"timeZone": end["timeZone"]} if end.get("timeZone") else tz_meta
            return (
                {"dateTime": nxt_aware.isoformat(), **tz_meta},
                {"dateTime": end_aware.isoformat(), **end_tz_meta},
            )
        cutoff = (now - duration).astimezone(start_dt.tzinfo)
        nxt = _parse_rrule(rules_text, start_dt, cutoff)
        if nxt is _UNPARSEABLE_RRULE or nxt is None:
            return nxt
        assert isinstance(nxt, datetime)
        tz_meta = {"timeZone": start["timeZone"]} if start.get("timeZone") else {}
        end_tz_meta = {"timeZone": end["timeZone"]} if end.get("timeZone") else tz_meta
        return (
            {"dateTime": nxt.isoformat(), **tz_meta},
            {"dateTime": (nxt + duration).isoformat(), **end_tz_meta},
        )
    if start.get("date"):
        try:
            s_day = date.fromisoformat(start["date"])
            e_day = date.fromisoformat(end["date"]) if end.get("date") else s_day + timedelta(days=1)
        except ValueError:
            return _UNPARSEABLE_RRULE
        span = max(1, (e_day - s_day).days)
        zone = _event_zone(start.get("timeZone")) or cal_tz
        today = now.astimezone(zone).date()
        dtstart = datetime.combine(s_day, time.min)
        cutoff = datetime.combine(today - timedelta(days=span - 1), time.min)
        nxt = _parse_rrule(rules_text, dtstart, cutoff)
        if nxt is _UNPARSEABLE_RRULE or nxt is None:
            return nxt
        assert isinstance(nxt, datetime)
        nxt_day = nxt.date()
        return {"date": nxt_day.isoformat()}, {"date": (nxt_day + timedelta(days=span)).isoformat()}
    return _UNPARSEABLE_RRULE


def _with_next_occurrence(e: dict, now: datetime, cal_tz: Any = UTC) -> tuple[dict, bool]:
    """Resolve a recurring master event to its next upcoming occurrence and report whether the event has ended.
    Preserves the master event's original start/end in ``_series_start``/``_series_end`` so fingerprints stay stable."""
    if e.get("recurrence"):
        orig_start = (e.get("start") or {}).get("dateTime") or (e.get("start") or {}).get("date")
        orig_end = (e.get("end") or {}).get("dateTime") or (e.get("end") or {}).get("date")
        nxt = _next_occurrence(e, now, cal_tz)
        if nxt is None:
            return e, True
        if nxt is _UNPARSEABLE_RRULE:
            return {**e, "_series_start": orig_start, "_series_end": orig_end}, False
        assert isinstance(nxt, tuple)
        next_start, next_end = nxt
        return {**e, "start": next_start, "end": next_end, "_series_start": orig_start, "_series_end": orig_end}, False
    return e, _ended(e, now, cal_tz)


def _cancel_key(e: dict) -> str:
    return f"{e['id']}:cancelled:{e.get('updated')}"


def _cancel_seen_keys(e: dict) -> list[str]:
    key = _cancel_key(e)
    seen_key = e.get("seen_key")
    return [key, str(seen_key)] if seen_key and str(seen_key) != key else [key]


async def _load_pending_cancels(mgr: IntegrationManager) -> list[dict]:
    store = getattr(getattr(mgr, "app", None), "store", None)
    if store is None or not hasattr(store, "get_meta"):
        return []
    raw = await store.get_meta(PENDING_CANCELS_META)
    if not raw:
        return []
    with contextlib.suppress(Exception):
        data = json.loads(raw)
        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict) and d.get("id")]
    return []


async def _save_pending_cancels(mgr: IntegrationManager, pending: list[dict]) -> None:
    store = getattr(getattr(mgr, "app", None), "store", None)
    if store is None or not hasattr(store, "set_meta"):
        return
    trimmed = [
        {
            "id": e["id"], "status": "cancelled",
            # which date of which series it was: the lookup later can fail, and Google may send nothing else (#635)
            **{k: e[k] for k in ("updated", "seen_key", "recurringEventId", "originalStartTime") if e.get(k)},
        }
        for e in pending if e.get("id")
    ]
    await store.set_meta(PENDING_CANCELS_META, json.dumps(trimmed) if trimmed else "")


def _declined(e: dict) -> bool:
    return any(a.get("self") and a.get("responseStatus") == "declined" for a in e.get("attendees") or [])


async def cancelled_item(
    mgr: IntegrationManager, e: dict, now: datetime, *, lookup: bool = True, cal_tz: Any = UTC
) -> dict | None:
    """A cancelled event as a ``cancelled_event`` item (#574), or None when it is already over. Google promises only
    the id of a cancelled event, so its details are looked up when they are missing and ``lookup`` is allowed; without
    them the consumer has to know the event already. A cancellation or decline the user made themselves comes through
    marked ``own_change``: the stored copy still has to hear that the event is gone (#642)."""
    if lookup and (not e.get("summary") or not e.get("start")):
        with contextlib.suppress(Exception):
            e = {**e, **await gapi(None, PID, "GET", f"{API}/calendars/primary/events/{quote(str(e['id']), safe='')}", mgr=mgr)}
    e, ended = _with_next_occurrence(e, now, cal_tz)
    if ended:
        return None
    item = {**normalize_event(e), "summary": e.get("summary") or "", "status": "cancelled"}
    if (e.get("organizer") or {}).get("self") or _declined(e):
        item["own_change"] = True
    return {**item, "_key": _cancel_key(e), "_event": CANCELLED_EVENT}


async def _event_pages(mgr: IntegrationManager, params: dict, max_pages: int) -> tuple[list[dict], str | None]:
    items: list[dict] = []
    page_token: str | None = None
    for _ in range(max_pages):
        p = dict(params)
        if page_token:
            p["pageToken"] = page_token
        res = await gapi(None, PID, "GET", f"{API}/calendars/primary/events", params=p, mgr=mgr)
        items.extend(res.get("items") or [])
        if res.get("nextSyncToken"):
            return items, str(res["nextSyncToken"])
        page_token = res.get("nextPageToken")
        if not page_token:
            break
    return items, None


async def _full_sync_token(mgr: IntegrationManager) -> str:
    _, token = await _event_pages(mgr, {"maxResults": 2500}, FULL_SYNC_PAGES)
    if not token:
        raise IntegrationError("Google Calendar has too many events to watch for changes, so it is checked on a timer instead.")
    return token


async def gcal_change_feed(mgr: IntegrationManager, cursor: str | None) -> FeedBatch:
    """Events created or changed since the stored sync token.

    No cursor: full sync to get a token (nothing emitted). 410 (token expired): full resync without
    re-emitting old events. Events already over are skipped; repeating meetings use their next upcoming
    date; cancelled ones come as ``cancelled_event`` with extra Google lookups capped per check.
    """
    if not cursor:
        return FeedBatch(cursor=await _full_sync_token(mgr), rebaselined=True)
    now = datetime.now(UTC)
    cal_tz = _tz(mgr)
    pending = await _load_pending_cancels(mgr)
    try:
        raw, token = await _event_pages(mgr, {"syncToken": cursor, "maxResults": 250}, FEED_PAGES)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 410:
            new_token = await _full_sync_token(mgr)
            # Drain any deferred bare cancellations saved before the 410 so none are lost across resync.
            if pending:
                pending_keys = [k for e in pending for k in _cancel_seen_keys(e)]
                already_seen = await mgr.feeds.seen(PID, pending_keys) if pending_keys and hasattr(mgr, "feeds") else set()
                drained, seen_keys, leftover = await _process_bare_cancels(mgr, pending, now, cal_tz, already_seen)
                return FeedBatch(
                    cursor=new_token, items=drained, rebaselined=True, seen_keys=seen_keys,
                    on_delivered=lambda: _save_pending_cancels(mgr, leftover),
                    note="Google Calendar asked for a full resync, so watching restarted from now.",
                )
            return FeedBatch(cursor=new_token, rebaselined=True,
                             note="Google Calendar asked for a full resync, so watching restarted from now.")
        raise

    # Merge any pending deferred bare cancellations with raw items (preserving recorded seen_key).
    pending_by_key = {_cancel_key(e): e for e in pending}
    combined_raw = list(pending) + [
        e for e in raw
        if not (e.get("id") and e.get("status") == "cancelled" and _cancel_key(e) in pending_by_key)
    ]

    items: list[dict] = []
    seen_keys: list[str] = []
    leftover_cancels: list[dict] = []
    lookups = 0
    bare_cancel_keys = [
        k for e in combined_raw
        if e.get("id") and e.get("status") == "cancelled" and (not e.get("summary") or not e.get("start"))
        for k in _cancel_seen_keys(e)
    ]
    already_seen = await mgr.feeds.seen(PID, bare_cancel_keys) if bare_cancel_keys and hasattr(mgr, "feeds") else set()
    for e in combined_raw:
        if not e.get("id"):
            continue
        if e.get("status") == "cancelled":
            needs_lookup = not e.get("summary") or not e.get("start")
            key = _cancel_key(e)
            if needs_lookup:
                if any(k in already_seen for k in _cancel_seen_keys(e)):
                    continue
                if lookups >= MAX_CANCEL_LOOKUPS:
                    leftover_cancels.append(e)
                    continue
                lookups += 1
            gone = await cancelled_item(mgr, e, now, lookup=needs_lookup, cal_tz=cal_tz)
            if gone is not None:
                items.append(gone)
            if needs_lookup and (gone is None or gone.get("_key") != key):
                # Claimed by FeedEngine.sync only after delivery so an interrupted check never drops cancellations.
                seen_keys.append(key)
            continue
        resolved, ended = _with_next_occurrence(e, now, cal_tz)
        if ended:
            continue
        item = normalize_event(resolved)
        item["_key"] = f"{resolved['id']}:{resolved.get('updated')}"
        item["_event"] = event_kind(resolved)
        if _declined(resolved):
            item["declined"] = True
        items.append(item)
    return FeedBatch(
        cursor=cursor if leftover_cancels else (token or cursor), items=items, seen_keys=seen_keys,
        on_delivered=lambda: _save_pending_cancels(mgr, leftover_cancels),
    )


async def _process_bare_cancels(
    mgr: IntegrationManager, candidates: list[dict], now: datetime, cal_tz: Any, already_seen: set[str]
) -> tuple[list[dict], list[str], list[dict]]:
    """Look up up to ``MAX_CANCEL_LOOKUPS`` bare cancellations; return ``(emitted, seen_keys, leftover)``."""
    emitted: list[dict] = []
    seen_keys: list[str] = []
    leftover: list[dict] = []
    lookups = 0
    for e in candidates:
        key = _cancel_key(e)
        if any(k in already_seen for k in _cancel_seen_keys(e)):
            continue
        if lookups >= MAX_CANCEL_LOOKUPS:
            leftover.append(e)
            continue
        lookups += 1
        gone = await cancelled_item(mgr, e, now, lookup=True, cal_tz=cal_tz)
        if gone is not None:
            emitted.append(gone)
        if gone is None or gone.get("_key") != key:
            seen_keys.append(key)
    return emitted, seen_keys, leftover


class GCalendarPlugin(GooglePlugin):
    id = PID
    display_name = "Google Calendar"
    description = (
        "See and manage your schedule. Sentient can list and search events, create, move and cancel them, find "
        "free time for meetings, and watch for new or changed events to prepare you or trigger tasks. Privacy "
        "filters hide events with chosen keywords or attendees."
    )
    category = "productivity"
    icon = "google-calendar"
    api_name = "Google Calendar API"
    api_slug = "calendar-json.googleapis.com"
    selection_hint = "Use to check the schedule, create/update/delete events, or find free time in Google Calendar."
    privacy_fields = ["keywords", "emails"]
    privacy_kind = "event"
    feed_kind = "calendar_sync_token"
    triggers = [{"event": "new_event", "label": "New event"}, {"event": "updated_event", "label": "Changed event"}]
    tools = [gcal_list_events, gcal_create_event, gcal_update_event, gcal_delete_event, gcal_quick_add,
             gcal_find_free_slots, gcal_list_calendars]

    async def change_feed(self, mgr: IntegrationManager, cursor: str | None) -> FeedBatch:
        return await gcal_change_feed(mgr, cursor)

    async def on_feed_reset(self, mgr: IntegrationManager) -> None:
        await _save_pending_cancels(mgr, [])

    async def poll(self, mgr: IntegrationManager, since: datetime) -> list[dict]:
        """Upcoming (next 14 days) events created, changed or cancelled since ``since``."""
        now = datetime.now(UTC)
        cal_tz = _tz(mgr)
        pending = await _load_pending_cancels(mgr)
        res = await gapi(None, PID, "GET", f"{API}/calendars/primary/events", mgr=mgr, params={
            "updatedMin": since.astimezone(UTC).isoformat(), "timeMin": now.isoformat(),
            "timeMax": (now + timedelta(days=14)).isoformat(), "singleEvents": "true", "orderBy": "startTime",
            "maxResults": 50})
        raw_items = res.get("items") or []
        items = [{**normalize_event(e), **({"declined": True} if _declined(e) else {})}
                 for e in raw_items if e.get("status") != "cancelled"]
        for i in items:
            i["_key"] = f"{i['id']}:{i.get('updated')}"
            i["_event"] = event_kind(i)
        raw_cancels = [e for e in raw_items if e.get("id") and e.get("status") == "cancelled"]
        pending_by_key = {_cancel_key(e): e for e in pending}
        all_cancels = list(pending) + [e for e in raw_cancels if _cancel_key(e) not in pending_by_key]
        all_cancel_keys = [k for e in all_cancels for k in _cancel_seen_keys(e)]
        already_seen = await mgr.feeds.seen(PID, all_cancel_keys) if all_cancel_keys and hasattr(mgr, "feeds") else set()
        gone: list[dict] = []
        next_pending: list[dict] = []
        lookups = 0
        for e in all_cancels:
            if any(k in already_seen for k in _cancel_seen_keys(e)):
                continue
            needs_lookup = not e.get("summary") or not e.get("start")
            if needs_lookup:
                if lookups >= MAX_CANCEL_LOOKUPS:
                    next_pending.append(e)
                    continue
                lookups += 1
            item = await cancelled_item(mgr, e, now, lookup=needs_lookup, cal_tz=cal_tz)
            if item is not None:
                gone.append(item)
                if needs_lookup:
                    # Keep on the pending list until feeds.emit records its key; the next check drops it if delivered.
                    next_pending.append({**e, "seen_key": item["_key"]})
        await _save_pending_cancels(mgr, next_pending)
        return items + gone


__all__ = ["GCalendarPlugin", "event_blocked", "free_slots", "normalize_event"]

PLUGIN = GCalendarPlugin()
