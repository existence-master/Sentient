"""The results of simple spreadsheet formulas (#183). Excel works them out when it opens a file, but previews (this app's,
a phone's, a mail program's) show only what is saved in it, so the common ones are saved with their result: sums,
averages, ``+ - * /``, percentages and references to cells of the same sheet. Anything else is None, and shown as the formula."""

from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Callable
from datetime import date

# Formulas Sentient writes: arithmetic and functions over cells. Nothing that reaches outside the file (links to other
# workbooks, web addresses, programs through DDE).
_ALLOWED = re.compile(r"=[A-Za-z0-9_+\-*/^().,:;$%&<>= \"'!]+")
_OUTSIDE = re.compile(r"\b(?:HYPERLINK|WEBSERVICE|FILTERXML|ENCODEURL|IMAGE|RTD|DDE|CALL|EXEC|REGISTER|INDIRECT|IMPORT\w*)\b", re.I)
_TOKEN = re.compile(r"\s*(?:(\d+\.?\d*|\.\d+)|(\$?[A-Za-z]{1,3}\$?\d{1,7})(?![\w(])|([A-Za-z]+)(?=\()|([-+*/^(),;:%]))")
_FUNCTIONS: dict[str, Callable[[list[float]], float]] = {
    "SUM": sum, "MIN": lambda v: min(v, default=0.0), "MAX": lambda v: max(v, default=0.0), "COUNT": lambda v: float(len(v)),
    "AVERAGE": lambda v: sum(v) / len(v), "PRODUCT": math.prod,
}
MAX_RANGE = 100_000
MAX_DEPTH = 60

Cell = tuple[int, int]  # row and column, from 0


def allowed(text: str) -> bool:
    return bool(_ALLOWED.fullmatch(text)) and not _OUTSIDE.search(text) and len(text) <= 1000


_QUOTED = re.compile(r"""("[^"]*"|'[^']*')""")


def tidy(text: str) -> str:
    """A formula the way a file has to hold it: commas between arguments, points in numbers and function names in capitals.
    Many people write ``=round(A1*1,5; 2)``, and Excel calls a file with that in it damaged."""
    parts = _QUOTED.split(text)
    semicolons = any(";" in p for p in parts[::2])
    for i in range(0, len(parts), 2):  # what is in quotes stays as it is
        if semicolons:
            parts[i] = re.sub(r"(?<![A-Za-z$\d.])(\d+),(\d+)", r"\1.\2", parts[i]).replace(";", ",")
        parts[i] = re.sub(r"[A-Za-z][A-Za-z0-9.]*(?=\()", lambda m: m[0].upper(), parts[i])
    return "".join(parts)


def plain(formula: object) -> str:
    """The formula of a cell openpyxl read, as people type it: newer functions are saved with a prefix. "" when it has none."""
    text = getattr(formula, "text", formula)  # one that fills several cells comes as an object
    if not isinstance(text, str) or not text.startswith("="):
        return ""
    return re.sub(r"\b_xl(?:fn|ws|pm|udf)\.", "", text)


def serial(day: date) -> int:
    """A date as the number Excel keeps for it. It counts a 29 February 1900 that never was."""
    days = (date(day.year, day.month, day.day) - date(1899, 12, 31)).days
    return days + 1 if days > 59 else days


def cell(ref: str) -> Cell:
    letters, digits = re.fullmatch(r"\$?([A-Za-z]+)\$?(\d+)", ref).groups()  # type: ignore[union-attr]
    col = 0
    for ch in letters.upper():
        col = col * 26 + ord(ch) - 64
    return int(digits) - 1, col - 1


class _Unknown(Exception):
    pass


class Sheet:
    """``value(row, col)`` gives a cell: a number, text, a formula (``=...``) or None."""

    def __init__(self, value: Callable[[int, int], object]):
        self._value = value
        self._done: dict[Cell, float | None] = {}
        self._open: set[Cell] = set()
        self._days: dict[Cell, bool] = {}

    def is_day(self, row: int, col: int, depth: int = 0) -> bool:
        """The cell holds a day, or its formula gives one. The days between two of them, or a count of them, aren't one."""
        value, key = self._value(row, col), (row, col)
        if not (isinstance(value, str) and value.startswith("=")):
            return isinstance(value, date)
        if key not in self._days:
            if depth > MAX_DEPTH:
                return False
            self._days[key] = False  # a formula that needs itself ends here
            with contextlib.suppress(RecursionError):  # hundreds of brackets
                self._days[key] = _gives_day(value[1:], lambda ref: self.is_day(*cell(ref), depth + 1))
        return self._days[key]

    def result(self, row: int, col: int) -> float | None:
        """The result of the formula in this cell, or None when it isn't a simple one."""
        key = (row, col)
        if key not in self._done:
            if key in self._open or len(self._open) > MAX_DEPTH:  # it needs itself, or goes on too long
                return None
            self._open.add(key)
            try:
                found = _Reader(str(self._value(row, col))[1:], self).all()
                self._done[key] = found if math.isfinite(found) else None
            except (_Unknown, ZeroDivisionError, OverflowError, ValueError, TypeError, RecursionError):
                self._done[key] = None
            finally:
                self._open.discard(key)
        return self._done[key]

    def number(self, key: Cell, *, in_range: bool = False) -> float | None:
        """A cell as a number. Text in a range is left out, as Excel does (None); text on its own is not known."""
        value = self._value(*key)
        if isinstance(value, str) and value.startswith("="):
            value = self.result(*key)
            if value is None:
                raise _Unknown
        if isinstance(value, date):
            return float(serial(value))
        if isinstance(value, bool) or not isinstance(value, int | float):
            if in_range:
                return None
            if value in (None, ""):
                return 0.0
            raise _Unknown
        return float(value)


_DAYS = {"DATE", "DATEVALUE", "EDATE", "EOMONTH", "NOW", "TODAY", "WORKDAY"}
_ANY = slice(None)
_FIRST = slice(1)
_LIKE_THEIRS = {"AVERAGE": _ANY, "IF": slice(1, None), "IFERROR": _ANY, "INDEX": _FIRST, "LARGE": _FIRST, "MAX": _ANY, "MAXIFS": _FIRST,
                "MEDIAN": _ANY, "MIN": _ANY, "MINIFS": _FIRST, "SMALL": _FIRST, "XLOOKUP": slice(2, 4)}  # the arguments a result is like
_REF = r"\$?[A-Za-z]{1,3}\$?\d{1,7}"


def _split(text: str, signs: str) -> list[str]:
    """Text, sign, text, ...: cut at the signs that aren't inside brackets or quotes."""
    out, depth, quoted = [""], 0, False
    for ch in text:
        if ch == '"':
            quoted = not quoted
        elif not quoted:
            depth += (ch == "(") - (ch == ")")
            if ch in signs and depth == 0:
                out += [ch, ""]
                continue
        out[-1] += ch
    return out


def _gives_day(text: str, day_at: Callable[[str], bool]) -> bool:
    if len(_split(text, "&<>=")) > 1:
        return False
    parts = ["+", *_split(text, "+-")]
    return sum(1 if sign == "+" else -1 for sign, part in zip(parts[::2], parts[1::2], strict=True) if _is_day(part.strip(), day_at)) == 1


def _is_day(part: str, day_at: Callable[[str], bool]) -> bool:
    if m := re.fullmatch(rf"({_REF})(?::({_REF}))?", part):
        return any(day_at(ref) for ref in m.groups() if ref)
    m = re.fullmatch(r"([A-Za-z]*)\((.*)\)", part, re.S)
    if m is None:
        return False
    name, inside = m[1].upper(), m[2]
    if not name:
        return _gives_day(inside, day_at)
    return name in _DAYS or (name in _LIKE_THEIRS and any(_gives_day(a, day_at) for a in _split(inside, ",;")[::2][_LIKE_THEIRS[name]]))


class _Reader:
    def __init__(self, text: str, sheet: Sheet):
        self.sheet = sheet
        self.tokens: list[tuple[str, str]] = []
        at = 0
        text = text.strip()
        while at < len(text):
            m = _TOKEN.match(text, at)
            if not m:
                raise _Unknown
            kind = ("number", "cell", "name", "sign")[(m.lastindex or 1) - 1]
            self.tokens.append((kind, m.group(m.lastindex or 1)))
            at = m.end()
        self.at = 0
        self.depth = 0

    def _peek(self) -> str:
        return self.tokens[self.at][1] if self.at < len(self.tokens) else ""

    def _take(self) -> tuple[str, str]:
        if self.at >= len(self.tokens):
            raise _Unknown
        self.at += 1
        return self.tokens[self.at - 1]

    def _expect(self, sign: str) -> None:
        if self._take()[1] != sign:
            raise _Unknown

    def all(self) -> float:
        value = self._sum()
        if self.at != len(self.tokens):
            raise _Unknown
        return value

    def _sum(self) -> float:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise _Unknown
        value = self._product()
        while self._peek() in {"+", "-"}:
            value = value + self._product() if self._take()[1] == "+" else value - self._product()
        self.depth -= 1
        return value

    def _product(self) -> float:
        value = self._power()
        while self._peek() in {"*", "/"}:
            value = value * self._power() if self._take()[1] == "*" else value / self._power()
        return value

    def _power(self) -> float:
        value = self._signed()
        while self._peek() == "^":
            self._take()
            power = self._signed()
            if abs(power) > 64:
                raise _Unknown
            value = value**power
            if isinstance(value, complex):
                raise _Unknown
        return value

    def _signed(self) -> float:
        sign = 1.0
        while self._peek() in {"+", "-"}:
            sign = -sign if self._take()[1] == "-" else sign
        value = self._one()
        while self._peek() == "%":
            self._take()
            value /= 100
        return sign * value

    def _one(self) -> float:
        kind, text = self._take()
        if kind == "number":
            return float(text)
        if kind == "cell":
            return self.sheet.number(cell(text)) or 0.0
        if text == "(":
            value = self._sum()
            self._expect(")")
            return value
        if kind == "name" and text.upper() in _FUNCTIONS:
            self._expect("(")
            values: list[float] = []
            while True:
                values += self._argument()
                sign = self._take()[1]
                if sign == ")":
                    return float(_FUNCTIONS[text.upper()](values))
                if sign not in {",", ";"}:
                    raise _Unknown
        raise _Unknown

    def _argument(self) -> list[float]:
        if self.at + 2 < len(self.tokens) and self.tokens[self.at][0] == "cell" and self.tokens[self.at + 1][1] == ":":
            first = cell(self._take()[1])
            self._expect(":")
            kind, text = self._take()
            if kind != "cell":
                raise _Unknown
            last = cell(text)
            rows = range(min(first[0], last[0]), max(first[0], last[0]) + 1)
            cols = range(min(first[1], last[1]), max(first[1], last[1]) + 1)
            if len(rows) * len(cols) > MAX_RANGE:
                raise _Unknown
            found = (self.sheet.number((r, c), in_range=True) for r in rows for c in cols)
            return [v for v in found if v is not None]
        if self.at + 1 < len(self.tokens) and self.tokens[self.at][0] == "cell" and self.tokens[self.at + 1][1] in {",", ";", ")"}:
            value = self.sheet.number(cell(self._take()[1]), in_range=True)
            return [] if value is None else [value]
        return [self._sum()]
