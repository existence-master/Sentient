"""Until when a memory is something to act on (#651). "Dad's flight lands at 6 pm on Friday" is worth a message on
Friday and wrong on Saturday, though it stays true. A memory about one event gets the time it is over (``act_until``):
after it, chats still recall the memory with that time, but proactivity and tasks leave it out (``for_action`` of
``FactMemory.recall``). The model only says whether it is such an event and on which day; code checks the day against
the memory's own words and reads the time itself."""

from __future__ import annotations

import contextlib
import re
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from typing import Any

from sentient.dates import NUMBERS, SPAN_RE, mentioned, written_dates

MAX_AHEAD = timedelta(days=400)
_DAY_RE = re.compile(r"\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|\b(?:today|tonight|tomorrow)\b", re.IGNORECASE)
# what comes back is never over
_AGAIN_RE = re.compile(
    r"\b(?:every|each|daily|weekly|monthly|yearly|annual(?:ly)?|usually|always|often|normally|recurring|anniversary"
    r"|(?:mon|tues|wednes|thurs|fri|satur|sun)days)\b|\bbirthday\b(?! (?:party|dinner|lunch|trip|celebration))", re.IGNORECASE)
_CLOCK_RE = re.compile(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*([ap])\.?m\b|(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])", re.IGNORECASE)

KINDS = {"event", "deadline"}  # afterwards there is nothing left to do about it
SYSTEM = """You read one note about {user} and say what kind of thing it is and on which day.

Reply with ONLY this JSON:
{{"kind": "one word from the list", "day": "YYYY-MM-DD or null"}}

Kinds:
- "event": something still to come, or going on now, that is finished after that day: a flight, visit, trip, stay, appointment, meeting, party, delivery, exam.
- "deadline": something {user} has to do or promised to do by that day.
- "start": something that begins that day and then goes on with no end named: a new job, a move, a course, a habit, a medicine, a membership.
- "past": it already happened. Words like "met", "went", "started", "bought".
- "other": anything else.

"day": the day it is on. When it lasts longer, its last day ("from 3 to 9 May" and "until 9 May" are 9 May). null when the note doesn't say it."""


def worth_asking(text: str) -> bool:
    """Whether the words name a day at all and nothing that comes back: most memories never reach the model."""
    return bool(_DAY_RE.search(text) or _in_days(text) or written_dates(text)) and not _AGAIN_RE.search(text)


def _in_days(text: str) -> bool:
    """"in 3 days", not "in a few days" or "in two weeks": those name no day."""
    return any(m[2].lower() != "week" and (m[1].isdigit() or m[1].lower() in NUMBERS) for m in SPAN_RE.finditer(text))


def _last_written(text: str, day: date) -> date:
    """"from 9 January to 15 January": the last of the days the words write out, when ``day`` is one of them."""
    dates = written_dates(text)
    if not any((d, m) == (day.day, day.month) for d, m, _ in dates):
        return day
    out = [day]
    for d, m, y in dates:
        if (m, d) == (day.day, day.month):  # 05/03 read the other way round
            continue
        for year in (y,) if y else (day.year, day.year + 1):
            with contextlib.suppress(ValueError):
                out.append(date(year, m, d))
    return max(x for x in out if x <= day + timedelta(days=60))


def messages(text: str, user: str, now: datetime) -> list[dict]:
    days = ", ".join(f"{now + timedelta(days=n):%A %Y-%m-%d}" for n in range(1, 8))
    return [
        {"role": "system", "content": SYSTEM.format(user=user or "the user")},
        {"role": "user", "content": f"Today is {now:%A %Y-%m-%d}. The next days: {days}.\n\nNote: {text}\n\nJSON:"},
    ]


def _latest_clock(text: str) -> time | None:
    found = []
    for m in _CLOCK_RE.finditer(text):
        if m[3]:
            hour, minute = int(m[1]), int(m[2] or 0)
            if not (1 <= hour <= 12 and minute < 60):
                continue
            hour = hour % 12 + (12 if m[3].lower() == "p" else 0)
        else:
            hour, minute = int(m[4]), int(m[5])
        found.append(time(hour, minute))
    return max(found, default=None)


def parse_answer(raw: Any, text: str, now: datetime, tz: tzinfo) -> str | None:
    """The time in UTC, or None: no such event, a day the words don't back, or one that has passed."""
    if not isinstance(raw, dict) or str(raw.get("kind")).strip().lower() not in KINDS:
        return None
    try:
        day = date.fromisoformat(str(raw.get("day"))[:10])
    except ValueError:
        return None
    today = now.astimezone(tz).date()
    if not today <= day <= today + MAX_AHEAD or not mentioned(day, text, today):
        return None
    until = datetime.combine(_last_written(text, day), _latest_clock(text) or time(23, 59), tzinfo=tz).astimezone(UTC)
    return until.isoformat() if until > now else None


def normalize(value: Any, tz: tzinfo) -> str | None:
    """A time somebody set, in UTC; without an offset it is in ``tz``. ValueError when it isn't a time."""
    if value is None or value == "":
        return None
    when = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return (when if when.tzinfo else when.replace(tzinfo=tz)).astimezone(UTC).isoformat()


def passed(memory: dict, now: datetime | None = None) -> bool:
    until = memory.get("act_until")
    return bool(until) and str(until) <= (now or datetime.now(UTC)).isoformat()


def note(memory: dict, tz: tzinfo | None, now: datetime | None = None) -> str:
    """What a prompt says after the memory, or ""."""
    if not memory.get("act_until"):
        return ""
    when = datetime.fromisoformat(memory["act_until"]).astimezone(tz)
    said = f"{when:%A} {when.day} {when:%B %Y}" + ("" if (when.hour, when.minute) == (23, 59) else f", {when:%H:%M}")
    return f" (over since {said}: don't act on it)" if passed(memory, now) else f" (only until {said})"
