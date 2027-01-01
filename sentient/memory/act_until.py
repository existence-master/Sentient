"""Until when a memory is something to act on (#651). "Dad's flight lands at 6 pm on Friday" is worth a message on
Friday and wrong on Saturday, though it stays true. A memory about one event gets the time it is over (``act_until``):
after it, chats still recall the memory with that time, but proactivity and tasks leave it out (``for_action`` of
``FactMemory.recall``). The model only says whether it is such an event and on which day; code checks the day against
the memory's own words and reads the time itself."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from typing import Any

from sentient.dates import MONTH, NUMBERS, SPAN_RE, dates_at, written_dates

MAX_AHEAD = timedelta(days=400)
_DAY_RE = re.compile(r"\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|\b(?:today|tonight|tomorrow)\b", re.IGNORECASE)
# what comes back is never over
_AGAIN_RE = re.compile(
    r"\b(?:every|each|daily|weekly|monthly|yearly|annual(?:ly)?|usually|always|often|normally|recurring|anniversary"
    r"|(?:mon|tues|wednes|thurs|fri|satur|sun)days)\b|\bbirthday\b(?! (?:party|dinner|lunch|trip|celebration))", re.IGNORECASE)
_CLOCK_RE = re.compile(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*([ap])\.?m\b|(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])", re.IGNORECASE)
# between the two days or times of a range
_TO = r"\s*,?\s*(?:to|until|till|through|-|\u2013|\u2014)\s*(?:the\s+|on\s+|at\s+)?\s*"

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


@dataclass(frozen=True)
class _Day:
    """A day the words name, where they do, and which days it can mean ("05/03", "the 11th", "Friday" on a Friday)."""

    start: int
    end: int
    days: frozenset[date]


def _days(text: str, now: datetime) -> list[_Day]:
    """Every day in the text, in order. What names no exact day ("in a few days", "6 people") isn't there."""
    today, out = now.date(), []
    written = dates_at(text)

    def valid(d: int, m: int, years: Iterable[int]) -> set[date]:
        found = set()
        for y in years:
            with contextlib.suppress(ValueError):
                found.add(date(y, m, d))
        return found

    years = (today.year, today.year + 1)
    for start, end, d, m, y in written:
        out.append(_Day(start, end, frozenset(valid(d, m, (y,) if y else years))))
        # "3 to 5 March", "March 3 to 5": the other day is only a number
        if before := re.search(rf"(?<![\d:./])(\d{{1,2}})(?:st|nd|rd|th)?{_TO}$", text[:start], re.IGNORECASE):
            out.append(_Day(before.start(1), before.end(1), frozenset(valid(int(before[1]), m, (y,) if y else years))))
        if after := re.match(rf"{_TO}(\d{{1,2}})(?:st|nd|rd|th)?\b(?![:./]\d|\s*[ap]\.?m\b|(?: of)? {MONTH})", text[end:], re.IGNORECASE):
            out.append(_Day(end + after.start(1), end + after.end(1), frozenset(valid(int(after[1]), m, (y,) if y else years))))
    taken = [(x.start, x.end) for x in out]
    for m in re.finditer(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)\b", text, re.IGNORECASE):  # "until the 11th"
        if not any(a <= m.start() < b for a, b in taken):
            near = {today + timedelta(days=n) for n in range(32)}
            out.append(_Day(m.start(), m.end(), frozenset(x for x in near if x.day == int(m[1]))))
    for m in _DAY_RE.finditer(text):
        word = m[0].lower()
        if word in {"today", "tonight", "tomorrow"}:
            days = {today + timedelta(days=word == "tomorrow")}
        else:
            week = 14 if re.search(r"\bnext $", text[:m.start()], re.IGNORECASE) else 8
            days = {x for x in (today + timedelta(days=n) for n in range(week)) if f"{x:%A}".lower() == word}
        out.append(_Day(m.start(), m.end(), frozenset(days)))
    for m in SPAN_RE.finditer(text):
        count = int(m[1]) if m[1].isdigit() else NUMBERS.get(m[1].lower())
        if count is not None and m[2].lower() != "week" and count < 1000:
            at = now + (timedelta(days=count) if m[2].lower() == "day" else timedelta(hours=count))
            out.append(_Day(m.start(), m.end(), frozenset({at.date()})))
    return sorted(out, key=lambda x: x.start)


def _last_day(text: str, day: date, days: list[_Day]) -> date:
    """"from 9 January to 15 January" is over on the 15th. Only for days the words join like that."""
    for i, first in enumerate(days[:-1]):
        between = _CLOCK_RE.sub("", text[first.end:days[i + 1].start])
        if day in first.days and re.fullmatch(_TO, between, re.IGNORECASE):
            later = [x for x in days[i + 1].days if day < x <= day + timedelta(days=60)]
            if later:
                return min(later)
    return day


def messages(text: str, user: str, now: datetime) -> list[dict]:
    days = ", ".join(f"{now + timedelta(days=n):%A %Y-%m-%d}" for n in range(1, 8))
    return [
        {"role": "system", "content": SYSTEM.format(user=user or "the user")},
        {"role": "user", "content": f"Today is {now:%A %Y-%m-%d}. The next days: {days}.\n\nNote: {text}\n\nJSON:"},
    ]


def _clocks(text: str) -> list[tuple[int, int, time]]:
    found = []
    for m in _CLOCK_RE.finditer(text):
        if m[3]:
            hour, minute = int(m[1]), int(m[2] or 0)
            if not (1 <= hour <= 12 and minute < 60):
                continue
            hour = hour % 12 + (12 if m[3].lower() == "p" else 0)
        else:
            hour, minute = int(m[4]), int(m[5])
        found.append((m.start(), m.end(), time(hour, minute)))
    return found


def _end_of(text: str, day: date, days: list[_Day]) -> datetime:
    """The last time the words give for that day, each time belonging to the day it stands next to; else its end."""
    def gap(clock: tuple[int, int, time], x: _Day) -> int:
        between = text[clock[1]:x.start] if clock[1] <= x.start else text[x.end:clock[0]]
        # " and lands at ": the day before such a word belongs to something else
        return len(between) + (100 if re.search(r"[,;]|\b(?:and|then|but)\b", between, re.IGNORECASE) else 0)

    ends, before, its_day = [], None, None
    for clock in _clocks(text):
        nearest = min(days, key=lambda x: gap(clock, x), default=None)
        # "from 9 pm to 1 am": the next day
        overnight = before and clock[2] < before[2] and re.fullmatch(_TO, text[before[1]:clock[0]], re.IGNORECASE)
        if overnight and nearest is not its_day:  # "on Friday from 11 pm to 1 am Saturday" names it already
            if day in nearest.days:
                ends.append(datetime.combine(day, clock[2]))
            elif day in its_day.days and day + timedelta(days=1) in nearest.days:
                ends.append(datetime.combine(day + timedelta(days=1), clock[2]))
        elif nearest is None or day in nearest.days:
            ends.append(datetime.combine(day + timedelta(days=bool(overnight)), clock[2]))
        before, its_day = clock, nearest
    return max(ends, default=datetime.combine(day, time(23, 59)))


def parse_answer(raw: Any, text: str, now: datetime, tz: tzinfo) -> str | None:
    """The time in UTC, or None: no such event, a day the words don't back, or one that has passed."""
    if not isinstance(raw, dict) or str(raw.get("kind")).strip().lower() not in KINDS:
        return None
    try:
        day = date.fromisoformat(str(raw.get("day"))[:10])
    except ValueError:
        return None
    here = now.astimezone(tz)
    days = _days(text, here)
    if not any(day in x.days for x in days):
        if len(days) != 1 or len(days[0].days) != 1:
            return None  # a day the words don't name
        if not re.match(r"(?:in|within|next)\b", text[days[0].start:days[0].end], re.IGNORECASE):
            return None
        [day] = days[0].days  # "in 3 days": a small model counts wrong, and there is only one day it can be
    if not here.date() <= day <= here.date() + MAX_AHEAD:
        return None
    until = _end_of(text, _last_day(text, day, days), days).replace(tzinfo=tz).astimezone(UTC)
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
