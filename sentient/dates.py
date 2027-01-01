"""The days a text names, read without a model. Small models make up dates, so a day they give only counts when the
words back it (:func:`mentioned`)."""

from __future__ import annotations

import re
from datetime import date

SPAN_RE = re.compile(r"\b(?:in|within|next) (?:the next )?(?:a )?(\w+) (hour|day|week)s?\b", re.IGNORECASE)
NUMBERS = {w: n for n, w in enumerate(
    ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen"], 1)} | {"a": 1, "an": 1}
MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_MONTHS = {m: n for n, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_DAY_MONTH_RE = re.compile(rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? {MONTH}(?:,? (\d{{4}}))?(?![a-z\d])", re.IGNORECASE)
_MONTH_DAY_RE = re.compile(rf"\b{MONTH} (\d{{1,2}})(?:st|nd|rd|th)?(?:,? (\d{{4}}))?(?!\d|:\d| (?:hours?|days?|weeks?)\b)", re.IGNORECASE)
_ISO_DAY_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_NUMERIC_DAY_RE = re.compile(r"(?<![\d./])(\d{1,2})[./](\d{1,2})[./](\d{4}|\d{2})(?!\d)")


def dates_at(text: str) -> list[tuple[int, int, int, int, int | None]]:
    """(start, end, day, month, year or None) of every date the text writes out. 01/02/2027 can mean either, so it
    counts as both."""
    out = [(*m.span(), int(m[1]), _MONTHS[m[2].lower()], int(m[3]) if m[3] else None) for m in _DAY_MONTH_RE.finditer(text)]
    out += [(*m.span(), int(m[2]), _MONTHS[m[1].lower()], int(m[3]) if m[3] else None) for m in _MONTH_DAY_RE.finditer(text)]
    out += [(*m.span(), int(m[3]), int(m[2]), int(m[1])) for m in _ISO_DAY_RE.finditer(text)]
    for m in _NUMERIC_DAY_RE.finditer(text):
        a, b, year = int(m[1]), int(m[2]), int(m[3]) + (2000 if len(m[3]) == 2 else 0)
        out += [(*m.span(), a, b, year), (*m.span(), b, a, year)]
    return out


def written_dates(text: str) -> list[tuple[int, int, int | None]]:
    """(day, month, year or None) of every date the text writes out (:func:`dates_at`)."""
    return [(d, m, y) for _, _, d, m, y in dates_at(text)]


def mentioned(day: date, text: str, sent: date) -> bool:
    """Small models make up dates: a day counts only when the text writes it, names its weekday, or says how near it is."""
    dates, away = written_dates(text), (day - sent).days
    if any((d, m) == (day.day, day.month) and y in (None, day.year) for d, m, y in dates):
        return True
    if not any(d == day.day for d, _, _ in dates) and (away <= 31 or any(m == day.month for _, m, _ in dates)) and re.search(
            rf"(?<![\d:]){day.day}(?:st|nd|rd|th)?(?!\d|:\d|\s*[ap]\.?m\b)", text, re.IGNORECASE):
        return True  # only its number: "until the 11th", "3 to 5 March"
    near = {0: r"\b(?:today|tonight)\b", 1: r"\btomorrow\b"}
    if away <= 7 and re.search(rf"\b{day:%A}\b" + (f"|{near[away]}" if away in near else ""), text, re.IGNORECASE):
        return True
    for m in SPAN_RE.finditer(text):
        count = int(m[1]) if m[1].isdigit() else NUMBERS.get(m[1].lower())
        days = None if count is None else count * {"hour": 1 / 24, "day": 1, "week": 7}[m[2].lower()]
        if away <= 14 if days is None else abs(away - days) <= 1:  # "in a few days" is no exact day
            return True
    return False
