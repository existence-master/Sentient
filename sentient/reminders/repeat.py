"""How a reminder or an alarm repeats (#706): every day, on some days of the week, every month or every year.

A repeat is ``{"every": "day"|"week"|"month"|"year", "times": ["08:00", "20:00"], "days": ["Monday"], "day": 1,
"month": 3}``: ``days`` only for a week, ``day`` for a month or a year, ``month`` only for a year. The times are the
user's own clock times, so 8 AM stays 8 AM when the clocks change or the user travels.
"""

from __future__ import annotations

import calendar
import re
from datetime import UTC, datetime, time, timedelta, tzinfo
from typing import Any

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MAX_TIMES = 6
_EVERY_DAY = {"daily", "day", "everyday", "days"}
_WEEKDAYS = {"weekday", "weekdays", "workday", "workdays"}
_WEEKENDS = {"weekend", "weekends"}
_PLAIN = {"weekly": "week", "week": "week", "monthly": "month", "month": "month", "yearly": "year", "annually": "year",
          "year": "year"}
HELP = ("It can repeat \"daily\", \"weekdays\", \"weekends\", on named days (\"monday, thursday\"), \"weekly\", "
        "\"monthly\" or \"yearly\".")


_NTH = re.compile(r"(?:on\s+)?(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+(?:day\s+)?(?:of\s+)?(?:every|each|the)\s+month"
                  r"|(?:every\s+month|monthly)\s+on\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?")


def _first_with_day(at: datetime, day: int) -> datetime:
    while at.day != day:
        at += timedelta(days=1)
    return at


class RepeatError(ValueError):
    """A repeat that can't be understood, in a plain sentence."""


def _day_name(word: str) -> str | None:
    w = word.lower().rstrip("s") if len(word) > 4 else word.lower()
    return next((d for d in DAYS if len(w) >= 3 and d.lower().startswith(w)), None)


def _times_and_date(at: str, tz: tzinfo) -> tuple[list[time], datetime | None]:
    """The clock times in ``at`` and the date of the first one, when it has one. "2027-02-01 09:00, 20:00"."""
    times: list[time] = []
    first: datetime | None = None
    for part in re.split(r"\s*(?:,|;|\band\b)\s*", at.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d{1,2}):(\d{2})(?::\d{2})?\s*([ap]m)?", part, re.I)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", part):
            raise RepeatError(f"{part} has no time: use YYYY-MM-DD HH:MM.")
        try:
            if m:
                hour = int(m[1])
                if m[3]:
                    hour = hour % 12 + (12 if m[3].lower() == "pm" else 0)
                when = time(hour, int(m[2]))
            else:
                full = datetime.fromisoformat(part.replace("Z", "+00:00").replace(" ", "T", 1))
                full = full.astimezone(tz) if full.tzinfo else full.replace(tzinfo=tz)
                when = time(full.hour, full.minute)
                first = first or full
        except ValueError:
            raise RepeatError(f"I couldn't read the time {part!r}: use HH:MM, or YYYY-MM-DD HH:MM.") from None
        if when not in times:
            times.append(when)
    return sorted(times), first


def read(repeat: str, at: str, now: datetime) -> tuple[dict, datetime]:
    """``(the repeat, when it first goes off)`` from a tool call's words: ``repeat`` "daily" and ``at`` "08:00, 20:00".
    ``now`` is aware, in the user's timezone. Raises ``RepeatError``."""
    tz = now.tzinfo or UTC
    times, start = _times_and_date(at or "", tz)
    repeat = re.sub(r"\s+at\s.*$", "", str(repeat or "").strip().lower())  # the time is in `at`
    if (m := _NTH.fullmatch(repeat)) and 1 <= (day := int(m[1] or m[2])) <= 31:  # "on the 3rd of every month"
        repeat, start = "monthly", _first_with_day(start or now, day)
    if not times:
        raise RepeatError("Say at what time: `at` (HH:MM, or several like \"08:00, 20:00\").")
    if len(times) > MAX_TIMES:
        raise RepeatError(f"A reminder can go off at most {MAX_TIMES} times a day.")
    words = [w for w in re.split(r"[^a-z]+", str(repeat or "").lower()) if w and w not in {"every", "each", "on", "and"}]
    out: dict[str, Any] = {"times": [f"{t:%H:%M}" for t in times]}
    days = [d for d in map(_day_name, words) if d]
    extra = [w for w in words if not _day_name(w) and w not in _EVERY_DAY | _WEEKDAYS | _WEEKENDS and w not in _PLAIN]
    if not words or extra or re.search(r"\d", str(repeat)):
        raise RepeatError(f"I can't repeat it {repeat!r}. {HELP}")
    if any(w in _WEEKDAYS for w in words):
        days += DAYS[:5]
    if any(w in _WEEKENDS for w in words):
        days += DAYS[5:]
    plain = {_PLAIN[w] for w in words if w in _PLAIN}
    if days and plain - {"week"}:
        raise RepeatError(f"I can't repeat it {repeat!r}. {HELP}")
    if days:
        out |= {"every": "week", "days": sorted(set(days), key=DAYS.index)}
        if len(out["days"]) == 7:
            out = {"times": out["times"], "every": "day"}
    elif not plain:
        out["every"] = "day"
    elif len(plain) > 1 or any(w in _EVERY_DAY for w in words):
        raise RepeatError(f"I can't repeat it {repeat!r}. {HELP}")
    else:
        out["every"] = plain.pop()
        if start is None:
            raise RepeatError("Say from which date it repeats: `at` \"YYYY-MM-DD HH:MM\".")
        if out["every"] == "week":
            out["days"] = [DAYS[start.weekday()]]
        else:
            out["day"] = start.day
            if out["every"] == "year":
                out["month"] = start.month
    after = now.astimezone(UTC)
    if start is not None:  # not before the day it was asked for
        midnight = datetime.combine(start.date(), time(), tzinfo=tz).astimezone(UTC)
        after = max(after, midnight - timedelta(seconds=1))
    first = next_after(out, after, tz)
    if first is None:
        raise RepeatError(f"I can't repeat it {repeat!r}. {HELP}")
    return out, first


def _on(repeat: dict, day: Any) -> bool:
    """Whether it goes off on this date. A month without that day has it on its last one (31 April: the 30th)."""
    every = repeat.get("every")
    if every == "day":
        return True
    if every == "week":
        return DAYS[day.weekday()] in (repeat.get("days") or [])
    if every == "year" and day.month != int(repeat.get("month") or 0):
        return False
    if every in {"month", "year"}:
        wanted = int(repeat.get("day") or 0)
        return wanted > 0 and day.day == min(wanted, calendar.monthrange(day.year, day.month)[1])
    return False


def next_after(repeat: dict, after: datetime, tz: tzinfo) -> datetime | None:
    """The next time it goes off (UTC), strictly after ``after``. None when the repeat makes no sense."""
    try:
        times = [time.fromisoformat(t) for t in repeat.get("times") or []]
    except (TypeError, ValueError):
        return None
    day = after.astimezone(tz).date()
    for _ in range(367 if times else 0):
        if _on(repeat, day):
            # a time the clocks skip (2:30 on the night they go forward) comes out as the moment after the jump
            due = sorted(datetime.combine(day, t, tzinfo=tz).astimezone(UTC) for t in times)
            found = next((d for d in due if d > after), None)
            if found is not None:
                return found
        day += timedelta(days=1)
    return None


def latest_until(repeat: dict, due: datetime, now: datetime, tz: tzinfo) -> tuple[datetime, datetime | None]:
    """``(the last time it was due up to now, the next one)``: a computer that was off for a week reminds once."""
    last = due
    nxt = next_after(repeat, last, tz)
    while nxt is not None and nxt <= now:
        last, nxt = nxt, next_after(repeat, nxt, tz)
    return last, nxt
