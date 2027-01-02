"""English quick commands (#150, #359): timers, one-off reminders and alarms, listing or cancelling them, and what's
next on the calendar; with Home Assistant connected, also lights and switches (#175): "turn off the living room
lights", "dim the bedroom lamp to 30%". While an alarm rings, "stop", "turn it off" and "snooze" (#390).

The grammar is deliberately narrow. A message must be *only* the command (with "please", "hey Sentient" and the
like around it); anything else, or anything that could mean two things, is left to the model:

- a clock time without AM or PM ("at 6") is ambiguous, unless it is written as 24-hour time ("18:00", "06:30");
- a repeating wish is read only when it is plain ("every day at 8 am", "on weekdays at 9 am", #706); "every two hours",
  "every other day" or "until Friday" is not;
- a day or time left over in what to remind about ("call Ravi on Wednesday" at 6 PM) may be when to remind, and "that
  day" or "about that" points at the chat, which only the model knows;
- "today at 9 AM" when 9 AM has passed, a day name, "tonight" without a time, "in a bit" all go to the model.

An alarm is the exception to the AM/PM rule, as on a phone: "set an alarm for 6:30" rings at the next 6:30, and
"wake me at 7" at the next 7 that is not in the evening. The confirmation always says which one.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Sequence
from datetime import datetime, time, timedelta

from sentient.agent.fastpath.base import ALARM, ANY, LIGHT, REMINDER, SWITCH, TIMER, Command
from sentient.lists.names import COMMON, name_key, split_items

code = "en"

MAX_TIMER_S = 24 * 3600
MAX_AHEAD_S = 366 * 24 * 3600

_SMALL = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_UNITS = {
    "second": 1, "seconds": 1, "sec": 1, "secs": 1,
    "minute": 60, "minutes": 60, "min": 60, "mins": 60,
    "hour": 3600, "hours": 3600, "hr": 3600, "hrs": 3600,
    "day": 86400, "days": 86400,
}
_PHRASES = [  # spoken lengths that are not "<number> <unit>"
    (r"\b(?:an|one) hour and a half\b", "90 minutes"),
    (r"\b(?:a|one) minute and a half\b", "90 seconds"),
    (r"\b(?:a |one )?half (?:an |a )?hour\b", "30 minutes"),
    (r"\b(?:a )?quarter (?:of an |an )?hour\b", "15 minutes"),
]
# a repeating wish is never a one-off reminder: _repeating reads the plain ones, the model the rest
_REPEATING = re.compile(
    r"\b(?:every|each|daily|weekly|monthly|yearly|hourly|weekdays?|weekends?|always|repeat(?:ing|edly)?)\b", re.I
)
_POLITE_HEAD = [
    r"(?:hey|hi|hello|ok|okay|yo)\s+{names}\b\s*",
    r"{names}\b\s+",
    r"(?:please|kindly)\s+",
    r"(?:can|could|would|will)\s+you(?:\s+please)?\s+",
    r"(?:i\s+(?:want|need|would\s+like)\s+you\s+to|i'd\s+like\s+you\s+to)\s+",
]
_STUCK_UNIT = re.compile(
    r"(?<=\d)(?=(?:s|secs?|seconds?|m|mins?|minutes?|h|hrs?|hours?|d|days?|w|wks?|weeks?|[ap]\.?m|[AP]\.?M)(?![a-zA-Z]))"
)
_POLITE_TAIL = r"\s+(?:please|thanks|thank\s+you|for\s+me)$"

# When a reminder's text still names a day or time, or points back to the chat, that may be part of when it is due (#688).
# "Tomorrow's meeting" only names a thing.
_PART = r"(?:day|morning|noon|afternoon|evening|night|week|weekend|month|year|time|date)"
_SPAN = r"(?:seconds?|minutes?|mins?|hours?|hrs?|days?|nights?|weeks?|months?|years?)"
_LONG_PART = rf"(?:{_PART}|january|february|march|april|may|june|july|august|september|october|november|december)"
_SHORT_DAY = r"(?:mon|tues?|weds?|thu(?:rs?)?|fri|sat|sun)\.?"
_NTH = r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|\w+teenth|twentieth|thirtieth|(?:twenty|thirty)[\s-]\w+)"
_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_LEFT_OVER_WHEN = re.compile(
    r"\b(?:(?:mon|tues|wednes|thurs|fri|satur|sun)days?|today|tonight|tomorrow|yesterday)\b(?!['\u2019])"
    rf"|\b(?:that|this|the\s+same|the\s+next|next|coming|following|previous|last)\s+(?:\w+\s+)?{_PART}\b(?!['\u2019])"
    rf"|\b(?:{_PART}|{_SPAN})\s+(?:before|after|earlier|later|prior|ahead|from\s+now)\b"
    rf"|\b(?:in|after|within)\s+(?:\w+\s+){{1,3}}{_SPAN}\b"
    r"|\b(?:at|by|around|before|until|till)\s+(?:\d|noon\b|midnight\b)"
    # short and spelled-out days only after a word that makes them one: "on Wed", "by the first", never "sat down"
    rf"|\b(?:on|by|before|until|till|from|since|next|this)\s+(?:{_SHORT_DAY}|the\s+{_NTH})(?=$|\s+(?:of|at|in|to)\b)"
    rf"|\b(?:end|start|beginning|middle|first|last)\s+(?:day\s+)?of\s+(?:the\s+|this\s+|next\s+)?{_LONG_PART}\b(?!['\u2019])"
    r"|\b(?:on|before|after|until|till)\s+(?:christmas|easter|diwali|eid|holi|thanksgiving|halloween|new\s+year)\b(?!['\u2019])"
    r"|\b(?:when|once|if|unless|as\s+soon\s+as)\s+(?:i|we|he|she|it|they|you|the|my)\b"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)\b|\b\d{{1,4}}[/-]\d{{1,2}}\b|\b{_MONTH}\s+\d|\b\d{{1,2}}\s+(?:of\s+)?{_MONTH}\b"
    r"|\bthen$", re.I,
)
_EACH_DAY = re.compile(r"\b(?:mon|tues|wednes|thurs|fri|satur|sun)days\b", re.I)  # "on Mondays"
_POINTS_BACK = re.compile(r"^(?:\w+\s+){0,2}(?:it|that|this|them|those|these)$", re.I)

_VERB = r"(?:set|start|create|make|put\s+on|run|add|begin|give\s+me)"
_TIMER_A = re.compile(
    rf"^(?:{_VERB}(?:\s+me)?\s+)?(?:(?:a|an|the|another|one\s+more)\s+)?(?:(?P<label>[a-z']+)\s+)?timer"
    r"(?:\s+(?:for|of|on|at))?\s+(?P<rest>.+)$", re.I,
)
_TIMER_B = re.compile(
    rf"^(?:{_VERB}(?:\s+me)?\s+)?(?:(?:a|an|another)\s+)?(?P<dur>.+?)[\s-]+timer"
    r"(?:\s+(?:called|named|labell?ed|for)\s+(?P<label>.+))?$", re.I,
)
_REMIND = r"(?:remind\s+me|(?:set|create|add|make)\s+(?:a\s+|me\s+a\s+)?reminder)"
_REMIND_RE = re.compile(rf"^{_REMIND}(?:\s+(?P<rest>.+))?$", re.I)
_WHEN_WORD = r"(?:in|after|at|for|by|on|today|tomorrow|tonight)"
_LINK = re.compile(r"\s+(to|that|about)\s+", re.I)
_CANCEL_VERB = r"(?:cancel|stop|end|turn\s+off|switch\s+off|dismiss|kill|clear|silence)"
_CANCEL_A = re.compile(
    rf"^{_CANCEL_VERB}(?P<all>\s+all(?:\s+of)?)?(?:\s+(?:the|my|that|this|those|these))?(?:\s+(?P<which>.+?))?"
    r"\s+(?P<kind>timers?|reminders?|alarms?)$", re.I,
)
_CANCEL_B = re.compile(
    rf"^{_CANCEL_VERB}(?:\s+(?:the|my|that|this))?\s+(?P<kind>timer|reminder|alarm)\s+(?:to|about|for|called|named|that)\s+"
    r"(?P<which>.+)$", re.I,
)
_LIST = [
    re.compile(
        r"^(?:what|which|show(?:\s+me)?|list|tell\s+me|read(?:\s+me)?)(?:\s+(?:are|is))?(?:\s+all)?\s+(?:my|the)"
        r"(?:\s+(?:active|current|running|upcoming))?\s+(?P<kind>timers?|reminders?|alarms?)"
        r"(?:\s+(?:(?:are|do\s+i\s+have|i\s+have)\s+)?(?:set|running|left|active|on))?$", re.I,
    ),
    re.compile(
        r"^(?:do\s+i\s+have|have\s+i\s+got|are\s+there|is\s+there|any)(?:\s+(?:any|a|an))?\s+(?P<kind>timers?|reminders?|alarms?)"
        r"(?:\s+(?:set|running|on|left))?$", re.I,
    ),
    re.compile(r"^(?:what|which)\s+(?P<kind>timers?|reminders?|alarms?)\s+(?:do\s+i\s+have|are\s+(?:set|running|on))$",
               re.I),
    re.compile(r"^(?:when(?:'s|\s+is)|what\s+time\s+is)\s+my\s+(?:next\s+)?(?P<kind>alarm)(?:\s+set(?:\s+for)?)?$", re.I),
    re.compile(r"^how\s+(?:much\s+time|long)(?:\s+(?:is|do\s+i\s+have|have\s+i\s+got))?\s+left"
               r"(?:\s+on\s+(?:my|the)\s+(?P<kind>timer))?$", re.I),
    re.compile(r"^(?:what's|what\s+is)\s+(?:left|the\s+time\s+left|remaining)\s+on\s+(?:my|the)\s+(?P<kind>timer)$",
               re.I),
]
_CLOCK = re.compile(
    r"^(?P<h>\d{1,2})(?:(?:[:.]|\s+)(?P<m>\d{2}))?(?:\s*o'?\s*clock)?\s*(?P<ap>[ap])?(?:\.?\s*m\b\.?)?"
    r"(?:\s+(?P<part>in\s+the\s+morning|in\s+the\s+afternoon|in\s+the\s+evening|at\s+night|tonight))?$", re.I,
)


_ALARM_A = re.compile(
    r"^(?:(?:set|create|make|add|put\s+on|start|schedule)\s+(?:me\s+)?(?:an?\s+|my\s+|the\s+)?)?alarm"
    r"(?:\s+(?P<rest>.+))?$", re.I,
)
_ALARM_B = re.compile(  # "set a 6:30 alarm", "set a 7 am alarm called gym"
    r"^(?:set|create|make|add)\s+(?:me\s+)?(?:an?\s+)?(?P<when>.+?)\s+alarm"
    r"(?:\s+(?:called|named|labell?ed)\s+(?P<label>.+))?$", re.I,
)
_WAKE = re.compile(r"^(?:wake\s+me(?:\s+up)?|get\s+me\s+up)\s+(?P<rest>.+)$", re.I)
_ALARM_LABEL = re.compile(r"\s+(?:called|named|labell?ed)\s+(?P<label>.+)$", re.I)
_EVENING_FROM = 19  # "wake me at 7" never means 7 PM; a nap "wake me at 4" may mean 4 PM
_CAL = r"(?:calendar|schedule|agenda|diary)"
_EVENT = r"(?:meeting|event|appointment|call)"
_CALENDAR_NEXT = [
    re.compile(rf"^(?:what's|what\s+is|whats|what)\s+(?:next|coming\s+up|up\s+next)\s+(?:on|in)\s+(?:my|the)\s+{_CAL}"
               r"(?:\s+today)?$", re.I),
    re.compile(rf"^(?:what's|what\s+is|whats|when's|when\s+is|where's|where\s+is)\s+my\s+next\s+{_EVENT}(?:\s+today)?$",
               re.I),
    re.compile(rf"^(?:what|which)\s+{_EVENT}\s+(?:do\s+i\s+have|have\s+i\s+got)\s+next$", re.I),
    re.compile(rf"^what\s+do\s+i\s+have\s+(?:next|coming\s+up)(?:\s+(?:on|in)\s+my\s+{_CAL})?$", re.I),
    re.compile(rf"^(?:show|tell)\s+me\s+(?:what's|what\s+is)\s+(?:next|coming\s+up)\s+(?:on|in)\s+my\s+{_CAL}$", re.I),
    re.compile(rf"^(?:show\s+me\s+)?my\s+next\s+{_EVENT}$", re.I),
    re.compile(rf"^next\s+(?:up\s+)?on\s+my\s+{_CAL}$", re.I),
]


# ---------------------------------------------------------------------------- text helpers
def _normalize(text: str) -> str:
    s = (text or "").replace(chr(0x2019), "'").replace(chr(0x2018), "'")
    s = _STUCK_UNIT.sub(" ", s)  # "10min" -> "10 min", "6pm" -> "6 pm"; "the 7th" and "the 3D print" stay
    s = re.sub(r"\s*,\s*", " ", s)
    s = " ".join(s.split())
    return s.strip(" .!?;:")


def _strip_polite(text: str, names: Sequence[str]) -> str:
    alts = "|".join(re.escape(n) for n in dict.fromkeys(n.strip() for n in [*names, "sentient"] if n and n.strip()))
    s = text
    changed = True
    while changed and s:
        changed = False
        for pat in _POLITE_HEAD:
            m = re.match(pat.format(names=f"(?:{alts})"), s, re.I)
            if m and m.end() < len(s):
                s, changed = s[m.end():], True
        m = re.search(_POLITE_TAIL, s, re.I)
        if m and m.start() > 0:
            s, changed = s[: m.start()], True
        s = s.strip(" .!?;:")
    return s


def _number(tokens: list[str], i: int) -> tuple[float | None, int]:
    if i >= len(tokens):
        return None, i
    tok = tokens[i].lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", tok):
        return float(tok), i + 1
    if tok in {"a", "an"}:
        return 1.0, i + 1
    if tok in _SMALL:
        return float(_SMALL[tok]), i + 1
    if "-" in tok:  # "twenty-five"
        head, _, tail = tok.partition("-")
        if head in _TENS and tail in _SMALL and 0 < _SMALL[tail] < 10:
            return float(_TENS[head] + _SMALL[tail]), i + 1
        return None, i
    if tok in _TENS:
        value = _TENS[tok]
        if i + 1 < len(tokens) and tokens[i + 1].lower() in _SMALL and 0 < _SMALL[tokens[i + 1].lower()] < 10:
            return float(value + _SMALL[tokens[i + 1].lower()]), i + 2
        return float(value), i + 1
    return None, i


def _half(m: re.Match) -> str:
    num, _ = _number([m.group(1)], 0)
    return f"{num + 0.5} {m.group(2)}s" if num is not None else m.group(0)


def parse_duration(text: str, *, days: bool = True) -> float | None:
    """Seconds in "10 minutes", "1 hour and 30 minutes", "half an hour", "ninety seconds", "ten-minute"; None when the
    words are anything else. ``days``: whether "2 days" is allowed."""
    s = re.sub(r"(?<=\d)(?=[a-zA-Z])", " ", text or "").lower()
    s = re.sub(r"-(?=(?:second|sec|minute|min|hour|hr|day)s?\b)", " ", s)  # "ten-minute"
    s = " " + " ".join(s.split()) + " "
    for pat, repl in _PHRASES:
        s = re.sub(pat, repl, s)
    s = re.sub(r"\b(\w+) and a half (second|minute|hour|day)s?\b", _half, s)
    tokens = s.split()
    total, parts, i = 0.0, 0, 0
    while i < len(tokens):
        if tokens[i] in {"and", "plus"} and parts:
            i += 1
            continue
        num, nxt = _number(tokens, i)
        if num is None or nxt >= len(tokens):
            return None
        mult = _UNITS.get(tokens[nxt])
        if mult is None or (mult == 86400 and not days):
            return None
        total += num * mult
        parts += 1
        i = nxt + 1
    return total if parts and total > 0 else None


def _clock(text: str) -> tuple[int, int] | None:
    """(hour, minute) of "6 pm", "6:30 p.m.", "18:00", "06:30", "noon", "seven in the evening"; None when it is not
    a time or the half of the day is unclear ("at 6", "6:30")."""
    s = " ".join((text or "").lower().replace("a.m.", "am").replace("p.m.", "pm").split())
    if s in {"noon", "midday", "12 noon"}:
        return 12, 0
    if s in {"midnight", "12 midnight"}:
        return 0, 0
    words = s.split()
    if words and not words[0][0].isdigit():  # "six pm", "six thirty pm", "seven in the evening"
        hour, nxt = _number(words, 0)
        if hour is None or hour != int(hour):
            return None
        rest = words[nxt:]
        minute: float | None = None
        if rest and not rest[0].startswith(("a", "p", "i", "o")) and rest[0] not in {"at", "tonight"}:
            minute, used = _number(rest, 0)
            if minute is None or minute != int(minute):
                return None
            rest = rest[used:]
        s = f"{int(hour)}" + (f":{int(minute):02d}" if minute is not None else "") + (" " + " ".join(rest) if rest else "")
    m = _CLOCK.match(s)
    if m is None:
        return None
    h, minute_s, ap, part = int(m["h"]), m["m"], (m["ap"] or "").lower(), (m["part"] or "").lower()
    mi = int(minute_s) if minute_s else 0
    if mi > 59 or h > 23:
        return None
    if ap or part:
        if h < 1 or h > 12:
            return None
        pm = ap == "p" or (not ap and part not in {"in the morning"})
        if ap == "a" and part and part != "in the morning":
            return None
        if ap == "p" and part == "in the morning":
            return None
        return (h % 12) + (12 if pm else 0), mi
    # no AM or PM: only 24-hour times are clear
    if h >= 13 or h == 0 or (m["h"].startswith("0") and minute_s is not None):
        return h, mi
    return None


def parse_when(text: str, now: datetime) -> tuple[datetime, float | None] | None:
    """When a reminder is due: ``(at, None)`` for a clock time, ``(at, seconds)`` for "in 20 minutes". ``now`` is aware,
    in the user's timezone. None when it is not clear."""
    s = " ".join((text or "").lower().split())
    m = re.match(r"^(?:in|after)\s+(.+)$", s)
    if m:
        seconds = parse_duration(m.group(1), days=True)
        if seconds is None or seconds > MAX_AHEAD_S:
            return None
        return now + timedelta(seconds=seconds), seconds
    day = None
    m = re.match(r"^(?:on\s+|for\s+)?(today|tomorrow|tonight)\s+(.+)$", s)
    if m:
        day, s = m.group(1), m.group(2)
    m = re.match(r"^(.+?)\s+(today|tomorrow|tonight)$", s)
    if m and day is None:
        s, day = m.group(1), m.group(2)
    s = re.sub(r"^(?:at|by|for|around)\s+", "", s)
    if day == "tonight" and re.fullmatch(r"\d{1,2}(?::\d{2})?", s):
        s += " pm"
    clock = _clock(s)
    if clock is None:
        return None
    hour, minute = clock
    date = now.date() + timedelta(days=1 if day == "tomorrow" else 0)
    at = datetime.combine(date, time(hour, minute), tzinfo=now.tzinfo)
    if day == "tonight" and hour < 12:
        return None
    if at <= now:
        if day in {"today", "tonight", "tomorrow"}:
            return None  # "today at 9 AM" after 9 AM: unclear what they meant
        at += timedelta(days=1)
    return at, None


def parse_alarm_time(text: str, now: datetime, *, wake: bool = False) -> tuple[datetime, float | None] | None:
    """When an alarm rings: like ``parse_when``, except that a clock time without AM or PM ("6:30", "at 7") is the next
    one, as on a phone, and for ``wake`` ("wake me at 7") the next one that is not in the evening. On "tomorrow", it is
    the morning one. None when it is not clear."""
    s = " ".join((text or "").lower().split())
    s = re.sub(r"^(?:for|at|to\s+(?:go\s+off|ring)\s+at)\s+", "", s)
    found = parse_when(s, now)
    if found is not None:
        return found
    if re.match(r"^(?:in|after)\s", s):
        return None
    day = None
    m = re.match(r"^(today|tomorrow)\s+(.+)$", s) or re.match(r"^(.+?)\s+(today|tomorrow)$", s)
    if m:
        day, s = (m.group(1), m.group(2)) if m.group(1) in {"today", "tomorrow"} else (m.group(2), m.group(1))
    s = re.sub(r"^(?:at|for)\s+", "", s)
    if not re.fullmatch(r"[a-z0-9:. ']+", s) or re.search(r"\b(?:am|pm|a|p|morning|afternoon|evening|night|tonight)\b", s):
        return None  # a half of the day was for parse_when, which found it unclear
    options = [c for c in (_clock(f"{s} am"), _clock(f"{s} pm")) if c is not None]
    if not options:
        return None
    if day == "tomorrow" or wake:
        options = [c for c in options if c[0] < _EVENING_FROM] or options[:1]
    base = now.date() + timedelta(days=1 if day == "tomorrow" else 0)
    times = sorted(
        datetime.combine(base + timedelta(days=extra), time(h, mi), tzinfo=now.tzinfo)
        for h, mi in options for extra in ((0,) if day else (0, 1))
    )
    future = [t for t in times if t > now]
    if not future or (day == "today" and future[0].date() != now.date()):
        return None
    return future[0], None


_DAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)day"
_AND = r"(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s+)"  # commas are gone by now: "monday wednesday and friday"
_DAY_LIST = rf"{_DAY}s?(?:{_AND}(?:every\s+|on\s+)?{_DAY}s?)*"
_NTH_DAY = r"(?:the\s+)?(?P<nth>\d{1,2})(?:st|nd|rd|th)"
_RHYTHMS = [  # how often, said before or after the time
    (re.compile(r"(?:(?:every|each)\s+(?:single\s+)?day|everyday|daily)"), "daily"),
    (re.compile(r"(?:(?:every|each|on)\s+)?(?:weekdays?|working\s+days?|work\s?days?)"), "weekdays"),
    (re.compile(r"(?:(?:every|each|on|at)\s+)?weekends?"), "weekends"),
    (re.compile(r"(?:every|each)\s+(?P<part>morning|afternoon|evening|night)"), "daily"),
    (re.compile(rf"(?:(?:every|each)\s+(?P<days>{_DAY_LIST})|(?:on\s+)?(?P<plural>{_DAY}s(?:{_AND}{_DAY}s)*))"),
     "days"),
    (re.compile(rf"(?:on\s+)?{_NTH_DAY}\s+(?:of\s+)?(?:every|each)\s+month|(?:every\s+month|monthly)\s+on\s+"
                r"(?:the\s+)?(?P<nth2>\d{1,2})(?:st|nd|rd|th)"), "monthly"),
    (re.compile(rf"(?:every\s+year|yearly)\s+on\s+(?P<date>.+)|(?:every\s+|on\s+)(?P<date2>.+?)\s+(?:every|each)\s+year"
                rf"|every\s+(?P<date3>(?:\d.*{_MONTH}|{_MONTH}.*\d.*))"), "yearly"),
]
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_IN_PART = {"morning": (4, 12, "am"), "afternoon": (12, 18, "pm"), "evening": (16, 24, "pm"), "night": (18, 24, "pm")}


def _month_day(text: str) -> tuple[int, int] | None:
    """(month, day) of "14 march", "the 14th of march", "march 14th"."""
    s = text.strip()
    m = re.fullmatch(rf"(?:the\s+)?(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<m>{_MONTH})", s) or \
        re.fullmatch(rf"(?P<m>{_MONTH})\s+(?:the\s+)?(?P<d>\d{{1,2}})(?:st|nd|rd|th)?", s)
    if m is None:
        return None
    month, day = _MONTHS.index(m["m"][:3]) + 1, int(m["d"])
    return (month, day) if 1 <= day <= calendar.monthrange(2028, month)[1] else None  # 2028 has a 29 February


def _times_of_day(text: str, part: str, morning: bool) -> list[str] | None:
    """["08:00", "20:00"] of "8 am and 8 pm". ``part``: "every night" says which half of the day. ``morning``: an
    alarm's 7 without AM or PM is 7 AM. None when one of them is not clear."""
    out = []
    for piece in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+|(?<=[ap]m)\s+(?=\d)", text):
        piece = re.sub(r"^at\s+", "", piece.strip())
        clock = _clock(piece)
        if clock is None and part:
            clock = _clock(f"{piece} {_IN_PART[part][2]}")
        if clock is None and morning:
            clock = _clock(f"{piece} am")
            clock = clock if clock is not None and 4 <= clock[0] < 12 else None
        if clock is None or (part and not _IN_PART[part][0] <= clock[0] < _IN_PART[part][1]):
            return None
        out.append(f"{clock[0]:02d}:{clock[1]:02d}")
    return out if len(set(out)) == len(out) <= 6 else None


def parse_repeat(text: str, now: datetime, *, alarm: bool = False) -> tuple[str, str] | None:
    """``(repeat, at)`` in the words of ``set_reminder`` (#706) for "every day at 8 am and 8 pm", "at 9 am on weekdays",
    "on the 1st of every month at noon". None when it is not exactly that: no time, or one that is not clear."""
    s = " ".join((text or "").lower().replace("a.m.", "am").replace("p.m.", "pm").split())
    s = re.sub(r"^for\s+", "", s)
    halves = [(s[: m.start()], s[m.end():]) for m in re.finditer(r"\s+(?:at\s+)?", s)]
    for left, right in halves:
        for rhythm, at in ((left, right), (right, left)):
            found = _rhythm(rhythm.strip(" ,"), re.sub(r"^at\s+", "", at.strip(" ,")), now, alarm)
            if found is not None:
                return found
    return None


def _rhythm(rhythm: str, at: str, now: datetime, alarm: bool) -> tuple[str, str] | None:
    for pattern, repeat in _RHYTHMS:
        m = pattern.fullmatch(rhythm)
        if m is None:
            continue
        named = m.groupdict()
        times = _times_of_day(at, named.get("part") or "", alarm)
        if times is None:
            continue
        if repeat == "days":
            listed = re.findall(_DAY, named["days"] or named["plural"])
            return ",".join(dict.fromkeys(listed)), ",".join(times)
        if repeat == "monthly":
            day, month = int(named["nth"] or named["nth2"]), None
            if not 1 <= day <= 31:
                return None
        elif repeat == "yearly":
            date = _month_day(named["date"] or named["date2"] or named["date3"])
            if date is None:
                continue
            month, day = date
        else:
            return repeat, ",".join(times)
        first = _first_date(now, day, month)
        return repeat, ",".join([f"{first:%Y-%m-%d} {times[0]}", *times[1:]])
    return None


def _first_date(now: datetime, day: int, month: int | None) -> datetime:
    """The next date with this day (today counts): a month that has a 31st for the 31st, a leap year for 29 February."""
    at = now.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    while at.day != day or (month and at.month != month):
        at += timedelta(days=1)
    return at


def _clean_message(text: str) -> str:
    return " ".join((text or "").split()).strip(" .!?;:")


# ---------------------------------------------------------------------------- the commands
def _timer(s: str) -> Command | None:
    m = _TIMER_A.match(s)
    if m:
        label = (m["label"] or "").lower()
        if label in {"new", "quick", "count", "countdown", "kitchen"}:
            label = ""
        rest = m["rest"]
        seconds = parse_duration(rest, days=False)
        if seconds is None:  # "for 10 minutes called pasta" / "for 8 minutes for the pasta"
            for sep in re.finditer(r"\s+(?:called|named|labell?ed|for)\s+", rest, re.I):
                seconds = parse_duration(rest[: sep.start()], days=False)
                if seconds is not None:
                    label = label or _label(rest[sep.end():])
                    break
        if seconds is not None:
            return _timer_command(seconds, label)
    m = _TIMER_B.match(s)
    if m:
        dur = m["dur"]
        dur = re.sub(r"^(?:a|an)\s+", "", dur, flags=re.I) if not re.match(r"^(?:a|an)\s+(?:minute|hour|second)\b", dur, re.I) else dur
        label = _label(m["label"] or "")
        seconds = parse_duration(dur, days=False)
        if seconds is None and " " in dur:  # "five minute pasta timer"
            head, _, last = dur.rpartition(" ")
            seconds = parse_duration(head, days=False)
            label = label or last.lower()
        if seconds is not None:
            return _timer_command(seconds, label)
    return None


def _label(text: str) -> str:
    words = re.sub(r"^(?:the|my|a|an)\s+", "", _clean_message(text), flags=re.I)
    return words[:40] if words and len(words.split()) <= 4 else ""


def _timer_command(seconds: float, label: str) -> Command | None:
    if seconds < 1 or seconds > MAX_TIMER_S:
        return None
    return Command("timer", seconds=round(seconds), label=label)


def _reminder(s: str, now: datetime) -> Command | None:
    m = _REMIND_RE.match(s)
    if m is None:
        return None
    rest = (m["rest"] or "").strip()
    if not rest:
        return None
    if _REPEATING.search(rest) or _EACH_DAY.search(rest):
        return _repeating(rest, now)
    # "remind me in 20 minutes [to stretch]"
    if re.match(rf"^{_WHEN_WORD}\b", rest, re.I):
        whole = parse_when(rest, now)
        if whole is not None:
            return _reminder_command(whole, "", "")
        for link in _LINK.finditer(rest):
            when = parse_when(rest[: link.start()], now)
            if when is not None:
                connector, message = link.group(1).lower(), rest[link.end():]
                # "at 6 pm to call Ravi on Wednesday" is unclear; "in 20 minutes" can't mean another day
                if when[1] is None and _says_when(connector, message):
                    return None
                return _reminder_command(when, message, connector)
        return None
    # "remind me to call Ravi at 6 pm"
    m = re.match(r"^(to|that|about)\s+(.+)$", rest, re.I)
    if m is None:
        return None
    connector, body = m.group(1).lower(), m.group(2)
    for split in re.finditer(rf"\s+(?={_WHEN_WORD}\b)", body, re.I):
        when = parse_when(body[split.end():], now)
        if when is not None:
            message = body[: split.start()]
            return None if _says_when(connector, message) else _reminder_command(when, message, connector)
    return None


def _repeating(rest: str, now: datetime) -> Command | None:
    """ "every day at 8 am to take my pills", "to take my pills every day at 8 am" (#706)."""
    whole = parse_repeat(rest, now)
    found = [(whole, "", "")] if whole else []
    for link in _LINK.finditer(rest) if not found else ():
        when = parse_repeat(rest[: link.start()], now)
        if when is not None:
            found.append((when, link.group(1).lower(), rest[link.end():]))
            break
    m = re.match(r"^(to|that|about)\s+(.+)$", rest, re.I)
    for split in re.finditer(r"\s+", m.group(2)) if m and not found else ():
        when = parse_repeat(m.group(2)[split.end():], now)
        if when is not None:
            found.append((when, m.group(1).lower(), m.group(2)[: split.start()]))
            break
    if not found:
        return None
    (repeat, times), connector, message = found[0]
    message = _clean_message(message)
    if (connector and not message) or _POINTS_BACK.match(message) or _REPEATING.search(message) \
            or _says_when(connector, message):
        return None
    return Command("reminder", repeat=repeat, times=times, message=message, connector=connector if message else "")


def _says_when(connector: str, message: str) -> bool:
    """Whether what to remind about holds a day or time of its own: "call Ravi on Wednesday", "that" + "day to leave"."""
    return bool(_LEFT_OVER_WHEN.search(f"{connector} {message}"))


def _reminder_command(when: tuple[datetime, float | None], message: str, connector: str) -> Command | None:
    at, seconds = when
    message = _clean_message(message)
    if (connector and not message) or _POINTS_BACK.match(message):
        return None
    return Command("reminder", at=at, seconds=seconds, message=message, connector=connector if message else "")


def _kind(word: str | None) -> str:
    w = (word or "").lower()
    if w.startswith("alarm"):
        return ALARM
    return TIMER if w.startswith("timer") else REMINDER if w.startswith("reminder") else ANY


def _alarm(s: str, now: datetime) -> Command | None:
    wake = _WAKE.match(s)
    label = ""
    if wake:
        rest = wake["rest"]
    else:
        m = _ALARM_A.match(s)
        if m is not None:
            rest = m["rest"] or ""
        else:
            m = _ALARM_B.match(s)
            if m is None:
                return None
            rest, label = m["when"], _label(m["label"] or "")
    if not rest.strip():
        return None
    named = _ALARM_LABEL.search(rest)
    if named and not _REPEATING.search(named["label"]):
        label, rest = _label(named["label"]) or label, rest[: named.start()]
    if _REPEATING.search(rest) or _EACH_DAY.search(rest):
        again = parse_repeat(rest, now, alarm=True)
        return Command("alarm", repeat=again[0], times=again[1], label=label) if again else None
    when = parse_alarm_time(rest, now, wake=bool(wake))
    if when is None:
        return None
    at, seconds = when
    return Command("alarm", at=at, seconds=seconds, label=label)


def _calendar(s: str) -> Command | None:
    return Command("calendar_next") if any(p.match(s) for p in _CALENDAR_NEXT) else None


def _cancel(s: str) -> Command | None:
    m = _CANCEL_B.match(s)
    if m:
        return Command("cancel", target=_kind(m["kind"]), which=_clean_message(m["which"]).lower())
    m = _CANCEL_A.match(s)
    if m is None:
        return None
    plural = m["kind"].lower().endswith("s")
    everything = bool(m["all"])
    if plural and not everything:
        return None  # "turn off reminders" may mean a setting: the model asks
    which = _clean_message(m["which"] or "").lower()
    return Command("cancel", target=_kind(m["kind"]), which=which, all=everything)


def _list(s: str) -> Command | None:
    for pat in _LIST:
        m = pat.match(s)
        if m:
            return Command("list", target=_kind(m.groupdict().get("kind")) if m.groupdict().get("kind") else TIMER)
    return None


# ---------------------------------------------------------------------------- lights and switches (#175)
_ON_OFF_A = re.compile(r"^(?:turn|switch|shut|put)\s+(?P<power>on|off)\s+(?P<target>.+)$", re.I)
_ON_OFF_B = re.compile(r"^(?:turn|switch|shut|put)\s+(?P<target>.+?)\s+(?P<power>on|off)$", re.I)
_ON_OFF_C = re.compile(  # "living room lights off", never a question ("is the porch light on")
    r"^(?!(?:is|are|was|were|what|which|why|how|do|does|did|can|could|should|would|will|when|who|where|leave|keep)\b)"
    r"(?P<target>.+?)\s+(?P<power>on|off)$", re.I,
)
_LEVEL = re.compile(
    r"^(?:set|dim|brighten|turn(?:\s+(?:up|down))?|put)\s+(?P<target>.+?)(?:\s+brightness)?\s+(?:to|at)\s+"
    r"(?P<level>\d{1,3})\s*(?:%|percent|per\s+cent)(?:\s+brightness)?$", re.I,
)
_DEVICES = {
    "light": (LIGHT, False), "lights": (LIGHT, True), "lamp": (LIGHT, False), "lamps": (LIGHT, True),
    "bulb": (LIGHT, False), "bulbs": (LIGHT, True), "switch": (SWITCH, False), "switches": (SWITCH, True),
    "plug": (SWITCH, False), "plugs": (SWITCH, True), "socket": (SWITCH, False), "sockets": (SWITCH, True),
}
# never a quick home command: settings, Sentient's own things, and locks and alarms (they always ask) go to the model
# ---------------------------------------------------------------------------- lists (#690)
_ON_LIST = r"(?:my\s+|the\s+|our\s+)?(?:(?P<name>[\w'-]+(?:\s+[\w'-]+){0,3}?)\s+)?list"
_LIST_ADD = re.compile(
    rf"^(?:add|put|stick|write|note)\s+(?:down\s+)?(?P<items>.+?)\s+(?:on\s*to|on|to|in\s*to|in)\s+{_ON_LIST}$", re.I)
_LIST_TAKE = [
    re.compile(rf"^(?:take|remove|delete|strike|scratch|cross|tick|check)\s+(?:off\s+)?(?P<items>.+?)\s+(?:off\s+of|off|from)\s+{_ON_LIST}$", re.I),
    re.compile(rf"^(?:cross|tick|check)\s+(?:off\s+)?(?P<items>.+?)\s+(?:off\s+)?on\s+{_ON_LIST}$", re.I),
]
_LIST_CLEAR = re.compile(rf"^(?:clear|empty)\s+(?:out\s+)?{_ON_LIST}$", re.I)
_LIST_READ = [
    re.compile(rf"^what(?:'s|\s+is|\s+do\s+i\s+have)\s+(?:left\s+)?(?:on|in)\s+{_ON_LIST}$", re.I),
    re.compile(rf"^(?:show|read|tell|give|check)\s+(?:me\s+)?(?:what's\s+on\s+)?{_ON_LIST}$", re.I),
]
_LIST_GOT = re.compile(r"^(?:i(?:'ve|\s+have)?|we(?:'ve|\s+have)?)\s+(?:just\s+|already\s+)?(?:got|bought|picked\s+up|grabbed)\s+(?P<items>.+?)"
                       r"(?:\s+(?:now|already))?$", re.I)
_LIST_NAMES = re.compile(r"^(?:(?:show|read|tell)\s+(?:me\s+)?(?:all\s+)?(?:of\s+)?my\s+lists|(?:what|which)\s+lists\s+do\s+i\s+have|"
                         r"what\s+are\s+my\s+lists)$", re.I)
_AND_IS_TWO = {"shopping", "packing", "gift", "gifts"}  # "eggs and milk" are two things on these
# what only the model can turn into things: words that point at something said before, or stand for several things
_NOT_ITEMS = re.compile(r"\b(?:it|this|that|these|those|them|everything|all|ingredients?|stuff|things?|items?|something|anything|"
                        r"same|what|which|whatever|from|then|also|but|instead)\b", re.I)
# "eggs to my shopping list and milk", "eggs to shopping and milk": two lists in one sentence
_TWO_LISTS = re.compile(r"\blists?\b|\s(?:on|onto|to|in|into|from|off)\s.+\sand\s", re.I)
_ITEM_WHEN = re.compile(r"\b(?:today|tomorrow|tonight|(?:mon|tues|wednes|thurs|fri|satur|sun)day|next|by|before|until|at\s+\d)\b", re.I)


def _lists(text: str, names: Sequence[str]) -> Command | None:
    """ "Add eggs, milk and bread to my shopping list", from the words as written: a comma here is between two things."""
    raw = " ".join((text or "").replace(chr(0x2019), "'").split())
    s = _strip_polite(re.sub(r"^((?:hey|hi|ok|okay|hello)?\s*[\w]+),\s+", r"\1 ", raw, flags=re.I), names)
    if _LIST_NAMES.match(s):
        return Command("list_names")
    for pattern in _LIST_READ:
        if m := pattern.match(s):
            return Command("list_read", list_name=m["name"] or "")
    if m := _LIST_CLEAR.match(s):
        return Command("list_take", list_name=m["name"] or "", all=True)
    if (m := _LIST_GOT.match(s)) and not _NOT_ITEMS.search(m["items"]):
        return Command("list_got", items=split_items(m["items"]))
    for action, pattern in [("list_add", _LIST_ADD), *(("list_take", p) for p in _LIST_TAKE)]:
        m = pattern.match(s)
        if m is None:
            continue
        said = m["items"]
        if _NOT_ITEMS.search(said) or _ITEM_WHEN.search(said) or _TWO_LISTS.search(said):
            return None
        items = split_items(said)
        if re.search(r"\sand\s", said, re.I) and name_key(m["name"] or "") not in _AND_IS_TWO:
            if "," in said or not list_is_common(m["name"] or ""):
                return None
            items = [said]  # "Pride and Prejudice" and "sign and send the form" are one thing
        return Command(action, list_name=m["name"] or "", items=items) if items and len(items) <= 20 else None
    return None


def list_is_common(name: str) -> bool:
    return name_key(name) in COMMON


def _list_name(name: str) -> str:
    """ "your shopping list", "your Goa trip list"."""
    return f"your {name.lower() if list_is_common(name) else name} list"


def _plain_join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" and {items[-1]}"


def list_added(result: dict) -> str:
    where, added, already = _list_name(str(result.get("list") or "")), result.get("added") or [], result.get("already_on_it") or []
    said = f"Added {_plain_join(added)} to {where}." if added else ""
    if already:
        said += f"{' ' if said else ''}Already on {'it' if said else where}: {_plain_join(already)}."
    return said


def list_read(result: dict) -> str:
    if "lists" in result:
        names = [f"{x['name']} ({x['left_on_list']})" for x in result["lists"]]
        return f"Your lists: {_plain_join(names)}." if names else 'You have no lists yet. Say "add eggs to my shopping list" to start one.'
    where, items = _list_name(str(result.get("list") or "")), result.get("items") or []
    if not items:
        return f"There is nothing on {where}."
    more = int(result.get("left_on_list") or 0) - 20
    return f"On {where}: " + (_plain_join(items) if more <= 0 else ", ".join(items[:20]) + f" and {more} more") + "."


def list_taken(result: dict, everything: bool) -> str:
    where, taken = _list_name(str(result.get("list") or "")), result.get("taken_off") or []
    if everything:
        return f"Cleared {where}." if taken else f"There was nothing on {where}."
    said = [f"Took {_plain_join(taken)} off {where}."] if taken else []
    if missing := result.get("not_on_it"):
        said.append(f"{_plain_join(missing)[:1].upper()}{_plain_join(missing)[1:]} {'is' if len(missing) == 1 else 'are'} not on "
                    f"{'it' if said else where}.")
    if unclear := result.get("more_than_one_matches"):
        said.append(f"More than one thing matches {_plain_join(unclear)}. Which one?")
    return " ".join(said)


_NOT_HOME = re.compile(r"\b(?:timers?|reminders?|notifications?|alerts?|approvals?|sentient|wi-?fi|bluetooth|"
                       r"computer|laptop|phone|everything|all of it|alarms?|locks?|unlock(?:ed)?)\b", re.I)


def _target(raw: str) -> tuple[str, str, bool, bool] | None:
    """``(which, device, plural, all)`` for a device as named: "the living room lights", "all the lights", "the lights
    in the kitchen", "the bedroom lamp". None when it is not a plain name of a device."""
    t = " ".join(raw.lower().split())
    everything = False
    m = re.match(r"^all(?:\s+of)?(?:\s+(?:the|my|our))?\s+(.+)$", t)
    if m:
        t, everything = m.group(1), True
    t = re.sub(r"^(?:the|my|our)\s+", "", t)
    m = re.match(r"^(?P<dev>.+?)\s+in\s+(?:the\s+|my\s+|our\s+)?(?P<room>.+)$", t)
    if m and m["dev"].split()[-1] in _DEVICES:  # "the lights in the kitchen" -> "kitchen lights"
        t = f"{m['room']} {m['dev']}"
    words = t.split()
    if not words or len(words) > 6 or _NOT_HOME.search(t) or not re.fullmatch(r"[a-z0-9' -]+", t):
        return None
    device, plural = _DEVICES.get(words[-1], ("", False))
    if everything and not plural:
        return None  # "all the lamp"
    if not device and len(words) > 4:
        return None
    return t, device, plural, everything


def _home(s: str) -> Command | None:
    m = _LEVEL.match(s)
    if m:
        found = _target(m["target"])
        level = int(m["level"])
        if found is None or found[1] != LIGHT or not 1 <= level <= 100:
            return None
        which, device, plural, everything = found
        return Command("home", which=which, device=device, plural=plural, all=everything, power="on", level=level)
    for pat in (_ON_OFF_A, _ON_OFF_B, _ON_OFF_C):
        m = pat.match(s)
        if m is None:
            continue
        found = _target(m["target"])
        if found is None or (pat is _ON_OFF_C and not found[1]):
            return None
        which, device, plural, everything = found
        return Command("home", which=which, device=device, plural=plural, all=everything, power=m["power"].lower())
    return None


# ---------------------------------------------------------------------------- this computer (#699)
_MUSIC = r"(?:the\s+|this\s+|my\s+)?(?:music|song|track|video|playback|podcast|audio\s*book)"
_SOUND = r"(?:the\s+|my\s+)?(?:(?:computer|laptop|pc|system)(?:'s)?\s+)?(?:volume|sound)"
_BIT = r"(?:\s+a\s+(?:bit|little))?"
_MEDIA = [
    (re.compile(rf"^(?:pause|stop|turn\s+off)\s+(?:playing\s+)?{_MUSIC}$", re.I), "pause"),
    (re.compile(rf"^(?:(?:resume|unpause|continue)\s+(?:playing\s+)?{_MUSIC}|(?:play|start)\s+(?:the|my)\s+music(?:\s+again)?)$", re.I),
     "play"),
    (re.compile(r"^(?:(?:(?:skip|play|go)\s+(?:to\s+)?)?(?:the\s+)?next\s+(?:song|track)|skip\s+(?:the|this)\s+(?:song|track))$", re.I), "next"),
    (re.compile(r"^(?:(?:play|go(?:\s+back)?)\s+(?:to\s+)?)?(?:the\s+)?previous\s+(?:song|track)$", re.I), "previous"),
]
_VOLUME_MOVE = [
    re.compile(rf"^(?:turn|put|bring)\s+{_SOUND}\s+(?P<way>up|down){_BIT}$", re.I),
    re.compile(rf"^turn\s+(?P<way>up|down)\s+{_SOUND}{_BIT}$", re.I),
    re.compile(r"^(?:computer\s+)?volume\s+(?P<way>up|down)$", re.I),
]
_VOLUME_TO = re.compile(
    rf"^(?:(?:set|turn|put|change|bring)\s+)?{_SOUND}(?:\s+(?:up|down))?\s+(?:to\s+|at\s+)?(?P<level>\d{{1,3}}|[a-z]+(?:[\s-][a-z]+)?)"
    r"(?:\s*%|\s+per\s*cent)?$", re.I)
_MUTE = re.compile(rf"^(?P<un>un)?mute\s+(?:{_SOUND}|(?:the\s+|my\s+)?(?:computer|laptop|pc))$", re.I)
_LOCK = re.compile(r"^lock\s+(?:(?:the|my|this)\s+)?(?:computer|laptop|pc|screen)$", re.I)
_OPEN_APP = re.compile(r"^(?:open|launch|start\s+up)\s+(?:up\s+)?(?:(?:the|my)\s+)?(?P<app>\S+(?:\s+\S+){0,4}?)(?:\s+(?:app|application|program))?$", re.I)


def _computer(s: str) -> Command | None:
    for pat, action in _MEDIA:
        if pat.match(s):
            return Command("media", power=action)
    for pat in _VOLUME_MOVE:
        if m := pat.match(s):
            return Command("volume", change=10 if m["way"].lower() == "up" else -10)
    if m := _VOLUME_TO.match(s):
        tokens = m["level"].lower().split()
        if tokens in (["max"], ["maximum"], ["full"]):
            return Command("volume", level=100)
        level, used = _number(tokens, 0)
        if level is not None and used == len(tokens) and level <= 100:
            return Command("volume", level=int(level))
        return None
    if m := _MUTE.match(s):
        return Command("mute", power="on" if m["un"] else "off")
    if _LOCK.match(s):
        return Command("lock")
    if m := _OPEN_APP.match(s):
        return Command("open_app", which=m["app"])
    return None


def computer_done(command: Command, result: dict) -> str:
    if result.get("status") in {"nothing_to_do", "partial"}:
        return str(result.get("detail") or "")
    if command.action == "media":
        return {"pause": "Paused.", "play": "Playing.", "next": "Skipped.", "previous": "Went back."}[command.power]
    if command.action == "mute" and result.get("muted"):
        return "The sound is off."
    if command.action in {"volume", "mute"}:
        return f"The volume is at {result.get('volume')}%."
    if command.action == "open_app":
        return f"Opening {result.get('opened')}."
    return "Locked."


# ---------------------------------------------------------------------------- a ringing alarm (#390)
_RING_LEAD = r"(?:(?:ok(?:ay)?|alright|all\s+right|oh|ugh|yes|yeah|fine)\s+)*"
_RING_IT = r"(?:it|that|this|alarm|(?:the|my|that|this)\s+(?:(?P<which>[a-z0-9:' ]{1,30}?)\s+)?alarm)"
_RING_STOP = [
    re.compile(rf"^{_RING_LEAD}(?:stop|silence|dismiss|cancel|mute)(?:\s+{_RING_IT})?(?:\s+now)?$", re.I),
    re.compile(rf"^{_RING_LEAD}(?:turn|switch|shut)\s+off\s+{_RING_IT}(?:\s+now)?$", re.I),
    re.compile(rf"^{_RING_LEAD}(?:turn|switch|shut)\s+{_RING_IT}\s+off(?:\s+now)?$", re.I),
    re.compile(rf"^{_RING_LEAD}(?:the\s+|my\s+)?alarm\s+off$", re.I),
    re.compile(rf"^{_RING_LEAD}(?:shut\s+up|quiet|be\s+quiet|enough|that's\s+enough|i'?m\s+(?:up|awake)|"
               r"i\s+am\s+(?:up|awake))(?:\s+now)?$", re.I),
]
_RING_SNOOZE = [
    re.compile(rf"^{_RING_LEAD}snooze(?:\s+{_RING_IT})?(?:\s+(?:for\s+)?(?:another\s+)?(?P<dur>.+?))?$", re.I),
    re.compile(rf"^{_RING_LEAD}(?:give\s+me\s+)?(?:another\s+)?(?P<n>\S+)\s+more\s+(?P<unit>minutes?|mins?)$", re.I),
]
SNOOZE_MAX_S = 180 * 60


def _ring_which(m: re.Match) -> str:
    return _clean_message(m.groupdict().get("which") or "").lower()


def _snooze_length(words: str) -> float | None:
    """Seconds in "5 minutes", "5 more minutes", "10" (minutes); None when unclear or not 1 minute to 3 hours."""
    w = " ".join(re.sub(r"\bmore\b", " ", words.lower()).split())
    if re.fullmatch(r"\d{1,3}", w):
        w += " minutes"
    seconds = parse_duration(w, days=False)
    return seconds if seconds is not None and 60 <= seconds <= SNOOZE_MAX_S else None


def ringing(text: str, names: Sequence[str] = ()) -> Command | None:
    """ "stop", "stop the alarm", "turn it off", "I'm up" -> ``alarm_stop``; "snooze", "snooze for 5 minutes",
    "5 more minutes" -> ``alarm_snooze``. Only asked while an alarm rings."""
    s = _strip_polite(_normalize(text), names)
    s = re.sub(r"\b(\w+)(?:\s+\1\b)+", r"\1", s, flags=re.I)  # "stop stop stop"
    if not s or len(s) > 80 or "\n" in (text or "").strip():
        return None
    for pat in _RING_STOP:
        m = pat.match(s)
        if m:
            return Command("alarm_stop", which=_ring_which(m))
    for pat in _RING_SNOOZE:
        m = pat.match(s)
        if m is None:
            continue
        found = m.groupdict()
        words = f"{found['n']} {found['unit']}" if found.get("unit") else (found.get("dur") or "")
        seconds = _snooze_length(words) if words else None
        if words and seconds is None:
            return None  # "snooze for a bit", "snooze notifications": the model
        return Command("alarm_snooze", seconds=seconds, which=_ring_which(m))
    return None


def parse(text: str, now: datetime, names: Sequence[str] = ()) -> Command | None:
    s = _strip_polite(_normalize(text), names)
    if not s or len(s) > 300 or "\n" in (text or "").strip():
        return None
    listed = _lists(text, names)
    if listed is not None:
        return listed
    for read in (_timer, _cancel, _list, _calendar, _computer):
        cmd = read(s)
        if cmd is not None:
            return cmd
    return _alarm(s, now) or _reminder(s, now) or _home(s)


# ---------------------------------------------------------------------------- what Sentient says
def duration(seconds: float) -> str:
    total = round(seconds)
    parts = []
    for size, name in ((86400, "day"), (3600, "hour"), (60, "minute"), (1, "second")):
        n, total = divmod(total, size)
        if n:
            parts.append(f"{n} {name}{'' if n == 1 else 's'}")
    if not parts:
        return "0 seconds"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + f" and {parts[-1]}"


def matches_duration(words: str, seconds: float) -> bool:
    w = re.sub(r"\b(minute|hour|second|day)\b", r"\1s", (words or "").lower())
    found = parse_duration(w, days=True)
    return found is not None and abs(found - seconds) < 1


def _clock_text(at: datetime | time) -> str:
    return f"{at.hour % 12 or 12}:{at.minute:02d} {'AM' if at.hour < 12 else 'PM'}"


def _day_text(at: datetime, now: datetime) -> str:
    days = (at.date() - now.date()).days
    if days == 0:
        return f"at {_clock_text(at)}"
    if days == 1:
        return f"tomorrow at {_clock_text(at)}"
    if days < 7:
        return f"on {at:%A} at {_clock_text(at)}"
    return f"on {at:%A} {at.day} {at:%B} at {_clock_text(at)}"


def _yours(text: str) -> str:
    """The user's words said back to them: "call my mom" -> "call your mom"."""
    return re.sub(r"\bmy\b", "your", re.sub(r"\bme\b", "you", text, flags=re.I), flags=re.I)


def _what(reminder: dict) -> str:
    message = str(reminder.get("message") or "")
    if not message:
        return ""
    connector = str(reminder.get("connector") or "to")
    return f"{connector} {_yours(message)}"


def _local(reminder: dict, now: datetime) -> datetime:
    at = reminder.get("fire_at")
    if isinstance(at, str):
        at = datetime.fromisoformat(at)
    return at.astimezone(now.tzinfo) if isinstance(at, datetime) else now


def timer_set(seconds: float, label: str) -> str:
    if label:
        return f"{label[:1].upper() + label[1:]} timer set for {duration(seconds)}."
    return f"Timer set for {duration(seconds)}."


def repeat_text(repeat: dict) -> str:
    """ "every day at 8:00 AM and 8:00 PM", "every weekday at 7:00 AM", "on the 1st of every month at 9:00 AM"."""
    days = [str(d) for d in repeat.get("days") or []]
    day = int(repeat.get("day") or 1)
    if repeat.get("every") == "week":
        often = {("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"): "every weekday",
                 ("Saturday", "Sunday"): "every Saturday and Sunday"}.get(tuple(days)) or f"every {_and(days)}"
    elif repeat.get("every") == "month":
        nth = "th" if 10 < day < 20 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
        often = f"on the {day}{nth} of every month"
    elif repeat.get("every") == "year":
        often = f"every year on {day} {calendar.month_name[int(repeat.get('month') or 1)]}"
    else:
        often = "every day"
    times = [_clock_text(time.fromisoformat(t)) for t in repeat.get("times") or []]
    return f"{often} at {_and(times)}" if times else often


def _when_text(reminder: dict, now: datetime) -> str:
    return repeat_text(reminder["repeat"]) if reminder.get("repeat") else _day_text(_local(reminder, now), now)


def reminder_set(reminder: dict, now: datetime) -> str:
    what = _what(reminder)
    if reminder.get("duration_s"):
        when = f"in {duration(float(reminder['duration_s']))}"
    else:
        when = _when_text(reminder, now)
    return f"OK, I'll remind you {what + ' ' if what else ''}{when}."


def length(seconds: float) -> str:
    """A length said before a noun: "10 minute", "1 hour 30 minute"."""
    total = round(seconds)
    parts = []
    for size, name in ((86400, "day"), (3600, "hour"), (60, "minute"), (1, "second")):
        n, total = divmod(total, size)
        if n:
            parts.append(f"{n} {name}")
    return " ".join(parts) or "0 second"


def _alarm_clock(reminder: dict) -> str:
    """ "7:00 AM" from the ``fire_at_local`` a tool result has, else ""."""
    local = reminder.get("fire_at_local")
    try:
        return _clock_text(datetime.fromisoformat(str(local))) if local else ""
    except ValueError:
        return ""


def name(reminder: dict) -> str:
    """ "pasta timer", "10 minute timer", "reminder to call Ravi", "7:00 AM alarm", "gym alarm"."""
    if reminder.get("kind") == ALARM:
        label = str(reminder.get("label") or "") or _alarm_clock(reminder)
        return f"{label} alarm" if label else "alarm"
    if reminder.get("kind") == TIMER:
        label = str(reminder.get("label") or "")
        return f"{label} timer" if label else f"{length(float(reminder.get('duration_s') or 0))} timer"
    what = _what(reminder)
    return f"reminder {what}" if what else "reminder"


def cancelled(reminders: list[dict]) -> str:
    if len(reminders) == 1:
        return f"Cancelled your {name(reminders[0])}."
    counts = [(sum(1 for r in reminders if r.get("kind") == kind), kind) for kind in (TIMER, ALARM, REMINDER)]
    counts = [(n, kind) for n, kind in counts if n]
    if len(counts) == 1:
        return f"Cancelled your {counts[0][0]} {counts[0][1]}s."
    return "Cancelled " + _and([f"{n} {kind}{'s' if n > 1 else ''}" for n, kind in counts]) + "."


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" and {items[-1]}"


def nothing(target: str) -> str:
    if target == TIMER:
        return "You don't have any timers running."
    if target == REMINDER:
        return "You don't have any reminders set."
    if target == ALARM:
        return "You don't have any alarms set."
    return "You don't have any timers or reminders set."


def listing(reminders: list[dict], now: datetime) -> str:
    timers = [r for r in reminders if r.get("kind") == TIMER]
    alarms = [r for r in reminders if r.get("kind") == ALARM]
    others = [r for r in reminders if r.get("kind") not in {TIMER, ALARM}]
    said = []
    if timers:
        items = []
        for r in timers[:5]:
            left = max(0.0, (_local(r, now) - now).total_seconds())
            label = str(r.get("label") or "") or duration(float(r.get("duration_s") or 0))
            items.append(f"{label}, {duration(left if left >= 60 else round(left)) if left >= 1 else 'ending now'}"
                         f"{' left' if left >= 1 else ''}")
        said.append(f"You have {len(timers)} timer{'s' if len(timers) > 1 else ''}: " + _join(items) + ".")
    if alarms:
        items = [(f"{r['label']}, " if r.get("label") else "") + (repeat_text(r["repeat"]) if r.get("repeat") else _alarm_day(_local(r, now), now)) for r in alarms[:5]]
        head = "You have" if not said else "And"
        said.append(f"{head} {len(alarms)} alarm{'s' if len(alarms) > 1 else ''}: " + _join(items) + ".")
    if others:
        items = [f"{_what(r) or 'a reminder'} {_when_text(r, now)}".strip() for r in others[:5]]
        head = "You have" if not said else "And"
        said.append(f"{head} {len(others)} reminder{'s' if len(others) > 1 else ''}: " + _join(items) + ".")
    return " ".join(said)


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else "; ".join(items[:-1]) + f"; and {items[-1]}"


def home_done(command: Command, count: int) -> str:
    if command.all and command.which in {"lights", "lamps", "bulbs", "switches", "plugs", "sockets"}:
        what = f"all the {command.which}"
    else:
        what = f"the {_yours(command.which)}"
    if command.level is not None:
        return f"Set {what} to {command.level}%."
    return f"Turned {command.power} {what}."


def _alarm_day(at: datetime, now: datetime) -> str:
    """ "7:00 AM tomorrow", "6:30 PM today", "7:00 AM on Friday"."""
    days = (at.date() - now.date()).days
    if days == 0:
        when = "today"
    elif days == 1:
        when = "tomorrow"
    else:
        when = f"on {at:%A}" if days < 7 else f"on {at:%A} {at.day} {at:%B}"
    return f"{_clock_text(at)} {when}"


def alarm_set(reminder: dict, now: datetime) -> str:
    label = str(reminder.get("label") or "")
    head = f"{label[:1].upper() + label[1:]} alarm" if label else "Alarm"
    if reminder.get("repeat"):
        return f"{head} set for {repeat_text(reminder['repeat'])}."
    at = _local(reminder, now)
    if reminder.get("duration_s"):
        return f"{head} set for {duration(float(reminder['duration_s']))} from now, at {_clock_text(at)}."
    return f"{head} set for {_alarm_day(at, now)}."


def alarm_stopped(reminders: list[dict]) -> str:
    return "Alarms stopped." if len(reminders) > 1 else "Alarm stopped."


def alarm_snoozed(reminder: dict, now: datetime) -> str:
    return f"Snoozed until {_clock_text(_local(reminder, now))}."


def alarm_due(reminder: dict, at: datetime, late: bool) -> tuple[str, str]:
    label = str(reminder.get("label") or "")
    title = f"Alarm: {label}" if label else "Alarm"
    if late:
        return title, f"Your {_clock_text(at)} alarm went off while Sentient wasn't running."
    return title, f"It's {_clock_text(at)}."


def _event_time(raw: object, now: datetime) -> tuple[datetime, bool] | None:
    """A calendar time in the user's timezone, and whether it was only a date (an all-day event)."""
    text = str(raw or "")
    try:
        if len(text) == 10:
            return datetime.combine(datetime.fromisoformat(text).date(), time(0, 0), tzinfo=now.tzinfo), True
        at = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (at if at.tzinfo else at.replace(tzinfo=now.tzinfo)).astimezone(now.tzinfo), False


def _event_title(ev: dict) -> str:
    return " ".join(str(ev.get("summary") or "An event").split())[:100]


def _event_text(ev: dict, start: datetime, all_day: bool, now: datetime) -> str:
    days = (start.date() - now.date()).days
    if days <= 0:
        day = "today"
    elif days == 1:
        day = "tomorrow"
    else:
        day = f"on {start:%A}" if days < 7 else f"on {start:%A} {start.day} {start:%B}"
    when = f"{day}, all day" if all_day else f"{day} at {_clock_text(start)}"
    place = " ".join(str(ev.get("location") or "").split())
    return f"{_event_title(ev)}, {when}" + (f" ({place})" if place and len(place) <= 40 else "")


def calendar_next(events: list[dict], now: datetime, days: int) -> str:
    """The event on now, today's all-day events, then the next event: a meeting later today is never hidden by an
    all-day event today."""
    ongoing, upcoming, all_day_today = [], [], []
    for ev in events:
        if not isinstance(ev, dict) or str(ev.get("status") or "").lower() == "cancelled":
            continue
        start = _event_time(ev.get("start"), now)
        if start is None:
            continue
        at, date_only = start
        all_day = bool(ev.get("all_day")) or date_only
        if all_day:
            end = _event_time(ev.get("end"), now)
            last = end[0].date() - timedelta(days=1) if end is not None else at.date()  # the end date is exclusive
            if at.date() > now.date():
                upcoming.append((at, True, ev))
            elif last >= now.date():  # today, or a few days that include today
                all_day_today.append(ev)
            continue
        if at > now:
            upcoming.append((at, False, ev))
            continue
        end = _event_time(ev.get("end"), now)
        if end is not None and end[0] > now:
            ongoing.append((end[0], ev))
    upcoming.sort(key=lambda item: (item[0], not item[1]))
    said = []
    if all_day_today:
        said.append("All day today: " + _and([_event_title(ev) for ev in all_day_today[:3]]) + ".")
    if ongoing:
        end_at, ev = ongoing[0]
        said.append(f"Right now: {_event_title(ev)}, until {_clock_text(end_at)}.")
    if upcoming:
        at, all_day, ev = upcoming[0]
        said.append(f"{'Next' if said else 'Next on your calendar'}: {_event_text(ev, at, all_day, now)}.")
        later = [u for u in upcoming[1:] if u[0].date() == at.date() and not u[1]]
        if later and not all_day:
            said.append(f"After that: {_event_text(later[0][2], later[0][0], False, now)}.")
    elif not said:
        return f"Nothing on your calendar in the next {days} days."
    return " ".join(said)


def failed(error: str) -> str:
    return f"I couldn't do that: {error}" if error else "I couldn't do that."


def unconfirmed(detail: str) -> str:
    detail = detail.strip().rstrip(".")
    return f"I tried, but {detail}." if detail else "I tried, but it didn't seem to work."


def timer_done(reminder: dict) -> tuple[str, str]:
    label = str(reminder.get("label") or "")
    if label:
        return "Timer done", f"Your {label} timer ({duration(float(reminder.get('duration_s') or 0))}) is done."
    return "Timer done", f"Your {name(reminder)} is done."


def reminder_due(reminder: dict, late_at: datetime | None) -> tuple[str, str]:
    message = str(reminder.get("message") or "").strip()
    body = (message[:1].upper() + message[1:]) if message else "You asked me to remind you now."
    if late_at is not None:
        body += f" (It was due at {_clock_text(late_at)}, while Sentient wasn't running.)"
    return "Reminder", body
