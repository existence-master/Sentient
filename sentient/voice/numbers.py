"""Times and numbers for spoken translation (#187).

Small models carry "8:45" into any language, and get "a quarter to nine" wrong: qwen3:8b made "las nueve y cuarto" of
it, and "half past eight" of the German "halb acht". A wrong train time is the worst thing an interpreter can say, so
spoken times become digits here, before the model sees them, and ``missing`` finds numbers that got lost on the way.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class _Words:
    hours: str  # one to twelve, {h} in the rules
    minutes: dict[str, int]
    rules: tuple[tuple[str, Callable[[int, int], int]], ...]  # pattern -> minutes after midnight
    ordinals: str = ""  # first to twelfth, {o}: "half of the eighth" is 7:30


def _past(h: int, m: int) -> int:
    return h * 60 + m


def _to(h: int, m: int) -> int:
    return h * 60 - m


def _half(h: int, _m: int) -> int:
    return h * 60 + 30


def _half_to(h: int, _m: int) -> int:
    return h * 60 - 30


def _q_past(h: int, _m: int) -> int:
    return h * 60 + 15


def _q_to(h: int, _m: int) -> int:
    return h * 60 - 15


_WORDS: dict[str, _Words] = {
    "en": _Words(
        "one two three four five six seven eight nine ten eleven twelve",
        {"five": 5, "ten": 10, "twenty": 20, "twenty-five": 25, "twenty five": 25},
        (
            (r"(?:a )?quarter (?:to|of|till) {h}", _q_to),
            (r"(?:a )?quarter (?:past|after) {h}", _q_past),
            (r"half[ -]past {h}", _half),
            (r"{m} (?:minutes )?past {h}", _past),
            (r"{m} minutes to {h}", _to),
            # "ten to six" can also be a span: only after a word that wants a time
            (r"(?<=\bat ){m} to {h}", _to), (r"(?<=\bby ){m} to {h}", _to), (r"(?<=\bit's ){m} to {h}", _to),
            (r"(?<=\bit is ){m} to {h}", _to), (r"(?<=\buntil ){m} to {h}", _to), (r"(?<=\bbefore ){m} to {h}", _to),
        ),
    ),
    "es": _Words(
        "una dos tres cuatro cinco seis siete ocho nueve diez once doce",
        {"cinco": 5, "diez": 10, "veinte": 20, "veinticinco": 25},
        (
            (r"{la}{h} menos cuarto", _q_to), (r"{la}{h} menos {m}", _to),
            (r"{la}{h} y cuarto", _q_past), (r"{la}{h} y media", _half), (r"{la}{h} y {m}", _past),
            (r"cuarto para las? {h}", _q_to), (r"{m} para las? {h}", _to),
        ),
    ),
    "de": _Words(
        "eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf",
        {"fünf": 5, "zehn": 10, "zwanzig": 20},
        (
            (r"fünf vor halb {h}", lambda h, _m: h * 60 - 35), (r"fünf nach halb {h}", lambda h, _m: h * 60 - 25),
            (r"viertel vor {h}", _q_to), (r"viertel nach {h}", _q_past), (r"halb {h}", _half_to),
            (r"{m} vor {h}", _to), (r"{m} nach {h}", _past),
        ),
    ),
    "fr": _Words(
        "une deux trois quatre cinq six sept huit neuf dix onze douze",
        {"cinq": 5, "dix": 10, "vingt": 20, "vingt-cinq": 25},
        (
            (r"{h} ?(?:heures?|h) moins (?:le |un )?quart", _q_to), (r"{h} ?(?:heures?|h) moins {m}", _to),
            (r"{h} ?(?:heures?|h) et (?:un )?quart", _q_past), (r"{h} ?(?:heures?|h) et demie?", _half),
            (r"{h} ?(?:heures?|h) {m}", _past),
        ),
    ),
    "it": _Words(
        "una due tre quattro cinque sei sette otto nove dieci undici dodici",
        {"cinque": 5, "dieci": 10, "venti": 20, "venticinque": 25},
        tuple((rf"(?<=\b{the}){rule}", fn) for the in ("le ", "alle ", "l'", "all'") for rule, fn in (
            (r"{h} meno (?:un )?quarto", _q_to), (r"{h} meno {m}", _to), (r"{h} e (?:un )?quarto", _q_past),
            (r"{h} e mezz[ao]", _half), (r"{h} e {m}", _past),
        )),
    ),
    "pt": _Words(
        "uma duas três quatro cinco seis sete oito nove dez onze doze",
        {"cinco": 5, "dez": 10, "quinze": 15, "vinte": 20},
        (
            (r"(?:um )?quarto para as? {h}", _q_to), (r"{m} para as? {h}", _to),
            (r"(?<=\bàs ){h} e meia", _half), (r"(?<=\bas ){h} e meia", _half), (r"{h} horas e meia", _half),
            (r"(?<=\bàs ){h} e quinze", _q_past), (r"(?<=\bas ){h} e (?:um )?quarto", _q_past),
        ),
    ),
    "nl": _Words(
        "een twee drie vier vijf zes zeven acht negen tien elf twaalf",
        {"vijf": 5, "tien": 10},
        (
            (r"{m} voor half {h}", lambda h, m: h * 60 - 30 - m), (r"{m} over half {h}", lambda h, m: h * 60 - 30 + m),
            (r"kwart voor {h}", _q_to), (r"kwart over {h}", _q_past), (r"half {h}", _half_to),
            (r"{m} voor {h}", _to), (r"{m} over {h}", _past),
        ),
    ),
    "hi": _Words(
        "एक दो तीन चार पांच छह सात आठ नौ दस ग्यारह बारह",
        {},
        (
            (r"पौने एक", lambda _h, _m: 12 * 60 + 45), (r"डेढ़ (?=बजे)", lambda _h, _m: 90), (r"ढाई (?=बजे)", lambda _h, _m: 150),
            (r"पौने {h}", _q_to), (r"सवा {h}", _q_past), (r"साढ़े {h}", _half),
        ),
    ),
    "ru": _Words(
        "час два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать",
        {},
        ((r"без четверти {h}", _q_to), (r"половин[ауе] {o}", _half_to), (r"четверть {o}", lambda h, _m: h * 60 - 45)),  # noqa: RUF001
        "первого второго третьего четвёртого пятого шестого седьмого восьмого девятого десятого одиннадцатого двенадцатого",
    ),
    "ja": _Words(
        "一 二 三 四 五 六 七 八 九 十 十一 十二",
        {"五": 5, "十": 10, "十五": 15, "二十": 20},
        ((r"{h}時半", _half), (r"{h}時{m}分前", _to), (r"{h}時{m}分", _past)),
    ),
}
_ONLY_TIMES = {"hi": r"(?= ?बजे)"}  # "साढ़े सात सौ" is 750, not a time

_Rule = tuple[re.Pattern[str], dict[str, int], dict[str, int], Callable[[int, int], int]]


def _plain(text: str) -> str:
    """Both ways of writing ё and the nukta are one letter."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", text)).replace("ё", "е").replace("छः", "छह").replace("पाँच", "पांच")  # noqa: RUF001


def _hours(words: str) -> dict[str, int]:
    return {w: n for n, w in enumerate(_plain(words).split(), 1)} | {str(n): n for n in range(1, 13)}


def _one_of(words: dict[str, int]) -> str:
    return "|".join(sorted(map(re.escape, words), key=len, reverse=True))


def _build() -> dict[str, list[_Rule]]:
    out: dict[str, list[_Rule]] = {}
    for code, lang in _WORDS.items():
        hours = _hours(lang.hours) | _hours(lang.ordinals)
        minutes = {_plain(w): n for w, n in lang.minutes.items()} | {str(n): n for n in lang.minutes.values()}
        edge = (r"(?<![一二三四五六七八九十百\d])", "") if code == "ja" else (r"(?<![\w:.,])", r"(?![\w])(?![:.,]\d)")
        end = _ONLY_TIMES.get(code, "")
        out[code] = []
        for pattern, fn in lang.rules:
            text = _plain(pattern).replace("{la}", r"(?:(?<=\bla )|(?<=\blas ))").replace("{m}", f"(?P<m>{_one_of(minutes)})")
            for mark, words in (("{h}", lang.hours), ("{o}", lang.ordinals)):
                text = text.replace(mark, f"(?P<h>{_one_of(_hours(words))})")
            tail = "" if "(?=" in pattern else end
            out[code].append((re.compile(f"{edge[0]}{text}{edge[1]}{tail}" if code != "hi" else f"{text}{tail}", re.I), hours, minutes, fn))
    return out


_RULES = _build()


def with_digits(text: str, code: str) -> str:
    """``text`` with the times of day that are said in words in digits: "a quarter to nine" -> "8:45"."""
    out = _plain(text) if code in ("hi", "ru") else text
    for pattern, hours, minutes, fn in _RULES.get(code, []):
        def write(m: re.Match[str], hours=hours, minutes=minutes, fn=fn) -> str:
            found = m.groupdict()
            total = fn(hours[(found.get("h") or "1").lower()], minutes[(found.get("m") or "0").lower()] if found.get("m") else 0)
            hour, minute = divmod(total, 60)
            return f"{hour or 12}:{minute:02d}" + (" " if m[0].endswith(" ") else "")

        out = pattern.sub(write, out)
    return out


_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
_GROUPED = re.compile(r"\d{1,3}(?:([.,])\d{3})(?:\1\d{3})*|\d{1,2}(?:,\d{2})+,\d{3}")  # 1,500 1.500.000 1,50,000
_SPACED = re.compile(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))")  # 1 500
# hour and minutes however a language writes them: 8:45, 8 h 45, 8時45分, las 8 y 45
_CLOCK = re.compile(r"(?<![\d.,:])(\d{1,2})(?!\d)[^\d,;!?\n]{1,10}?(\d{2})(?![\d]|[.,:]\d)")
# "half" in the languages of ``interpreter.LANGUAGES``: "7 e mezza", "halb 8"
_HALF = re.compile(
    r"half|hal[bv]|media|mezz|meia|demi|साढ़े|साडे|সাড়ে|అర|அரை|半|반|ครึ่ง|rưỡi|buçuk|setengah|pół|půl|fél|jumătate|"
    r"полови|пів|μισ|puoli|نصف|חצי", re.I)


def _western(text: str) -> str:
    return "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() and unicodedata.digit(c, None) is not None else c for c in text)


def _values(number: str) -> set[Decimal]:
    """What a written number may mean: "1,500" is fifteen hundred to some and one and a half to others."""
    out = set()
    if _GROUPED.fullmatch(number):
        out.add(Decimal(re.sub(r"[.,]", "", number)))
    whole, mark, rest = max(number.rpartition("."), number.rpartition(","), key=lambda p: len(p[0]))
    whole = re.sub(r"[.,]", "", whole)
    out.add(Decimal(f"{whole}.{rest}" if mark else rest))
    return out


def _has_time(hour: int, minute: int, text: str) -> bool:
    hours = {hour % 24, (hour + 12) % 24}
    clocks = {(int(h) % 24, int(m)) for h, m in _CLOCK.findall(text) if int(m) < 60}
    if any((h, minute) in clocks for h in hours):
        return True
    if minute not in (0, 30):
        return False
    with_minutes = {h for h, _ in clocks}
    alone = {int(n) % 24 for n in re.findall(r"(?<![\d.,:])\d{1,2}(?![\d]|[.,:]\d)", text)} - with_minutes
    if minute == 0:
        return bool(hours & alone)
    return bool(_HALF.search(text)) and bool((hours | {(h + 1) % 24 for h in hours}) & alone)  # "halb 8" is 7:30


def missing(source: str, translated: str) -> list[str]:
    """Times, prices and numbers from ten up in ``source`` that ``translated`` doesn't have. An hour may be in 24 hours,
    and a half hour in words."""
    said, got = _western(source), _western(translated)
    there = {v for text in (got, _SPACED.sub("", got)) for n in _NUMBER.findall(text) if ":" not in n for v in _values(n)}
    out = []
    for n in _NUMBER.findall(said):
        bits = re.findall(r"\d+", n)
        if ":" in n:
            found = len(bits) == 2 and _has_time(int(bits[0]), int(bits[1]), got)
        elif len(bits) == 1 and int(n) < 10:  # "3 bags" may well be "tres maletas"
            continue
        elif len(bits) > 2 and not _GROUPED.fullmatch(n):  # a date: its month may be a word now
            found = all(int(b) < 13 or Decimal(b) in there for b in bits) or n in got
        else:
            found = bool(_values(n) & there) or (  # "19 euros 90"
                len(bits) == 2 and re.search(rf"(?<!\d){bits[0]}[^\d.,;:!?\n]{{1,12}}{bits[1]}(?!\d)", got) is not None)
        if not found:
            out.append(n)
    return out
