"""Card numbers, bank and ID numbers in text: the one place that recognises them (#575, ADR 0036).

Used by the browser tools (``looks_like_card_number``, the ID field words) and by every path that decides an outgoing
call: ``check(tool, risk, arguments, ctx)`` says whether the call must ask first, or must not run at all. All of it is
patterns and checksums in code; no model takes part.

A kind that has a checksum must pass it, and one without needs its own shape or its name right before it:

- card: an issuer's prefix and length, and the Luhn check. 17 to 19 digits also need grouping or the word "card".
- IBAN: the country's exact length and the mod-97 check.
- Aadhaar: the Verhoeff check, and written 4-4-4 or named. A bare 12-digit number is usually a payment reference.
- PAN (India): its letter pattern; unnamed only a person's (fourth letter P).
- US Social Security number: written 3-2-4 in the issued ranges, or named.
- passport: only when named, since its number is just digits.

A word next to a number can only add a finding, never remove one: calling a card number an "order number", gluing a
prefix to it or putting it in an argument named ``chat_id`` changes nothing, since a model or an injected instruction
chooses those words. A ``Finding`` keeps the last four characters only, so nothing built from it can hold the number.
"""

from __future__ import annotations

import bisect
import html
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from sentient.tools.base import Risk, Tool
from sentient.tools.rules import sends_out

# words that name an ID number, shared with the browser's list of fields it never types into
SSN_WORDS = r"ssn|social security"
AADHAAR_WORDS = r"aadhaar|aadhar"

CARD, IBAN, AADHAAR, PAN, SSN, PASSPORT = "card", "iban", "aadhaar", "pan", "ssn", "passport"
_NAMES = {
    CARD: ("a", "card number"), IBAN: ("a", "bank account number (IBAN)"), AADHAAR: ("an", "Aadhaar number"),
    PAN: ("a", "PAN (Indian tax ID)"), SSN: ("a", "US Social Security number"), PASSPORT: ("a", "passport number"),
}
SECRET_REFUSAL = (
    "Not done: this includes a password or key that Sentient keeps for the user. Sentient never sends those, and "
    "nobody can allow it. Tell the user plainly, and don't try another way."
)


@dataclass(frozen=True)
class Finding:
    kind: str
    ending: str  # the last four characters; the number itself is never kept
    # nothing but the number's own look says what it is, so the card's words leave room for an order number
    unsure: bool = field(default=False, compare=False)

    def __str__(self) -> str:
        article, name = _NAMES[self.kind]
        return f"{article} {name} ending {self.ending}"

    @property
    def masked(self) -> str:
        return f"[{_NAMES[self.kind][1]} ending {self.ending}]"


@dataclass(frozen=True)
class Check:
    refusal: str = ""  # the call must not run, whoever says yes
    warning: str = ""  # the call must ask: one plain sentence for the approval card


# ----------------------------------------------------------------------------- checksums
def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def looks_like_card_number(text: str) -> bool:
    """A 13-19 digit number (spaces/dashes allowed) that passes the Luhn check. The browser's own, wider test for
    text it is about to type into a page; ``find`` is stricter, since a false alarm there interrupts a message."""
    for m in re.finditer(r"(?:\d[ -]?){13,19}", text or ""):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and luhn_ok(digits):
            return True
    return False


_D = ("0123456789", "1234067895", "2340178956", "3401289567", "4012395678", "5987604321", "6598710432", "7659821043",
      "8765932104", "9876543210")
_P = ("0123456789", "1576283094", "5803796142", "8916043527", "9453126870", "4286573901", "2793806415", "7046913258")


def verhoeff_ok(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = int(_D[c][int(_P[i % 8][int(ch)])])
    return c == 0


# IBAN length by country (SWIFT IBAN registry)
_IBAN_LENGTHS = {
    **dict.fromkeys(("NO",), 15), **dict.fromkeys(("BE",), 16), **dict.fromkeys(("DK", "FI", "FO", "GL", "NL", "FK", "SD"), 18),
    **dict.fromkeys(("MK", "SI"), 19), **dict.fromkeys(("AT", "BA", "EE", "KZ", "LT", "LU", "XK", "MN"), 20),
    **dict.fromkeys(("CH", "HR", "LI", "LV"), 21),
    **dict.fromkeys(("BG", "BH", "CR", "DE", "GB", "GE", "IE", "ME", "RS", "VA"), 22),
    **dict.fromkeys(("AE", "GI", "IL", "IQ", "TL", "OM", "SO"), 23),
    **dict.fromkeys(("AD", "CZ", "ES", "MD", "PK", "RO", "SA", "SE", "SK", "TN", "VG"), 24),
    **dict.fromkeys(("LY", "PT", "ST"), 25), **dict.fromkeys(("IS", "TR"), 26),
    **dict.fromkeys(("BI", "DJ", "FR", "GR", "IT", "MC", "MR", "SM"), 27),
    **dict.fromkeys(("AL", "AZ", "BY", "CY", "DO", "GT", "HU", "LB", "NI", "PL", "SV"), 28),
    **dict.fromkeys(("BR", "EG", "PS", "QA", "UA"), 29), **dict.fromkeys(("JO", "KW", "MU", "YE"), 30),
    **dict.fromkeys(("MT", "SC"), 31), "LC": 32, "RU": 33,
}


def iban_ok(value: str) -> bool:
    if _IBAN_LENGTHS.get(value[:2]) != len(value):
        return False
    return int("".join(str(int(ch, 36)) for ch in value[4:] + value[:4])) % 97 == 1


def _is_card(digits: str) -> bool:
    """The issuer's prefix and length, and the Luhn check."""
    n, two, three, four = len(digits), int(digits[:2]), int(digits[:3]), int(digits[:4])
    issued = (
        (digits[0] == "4" and n in {16, 19})  # Visa
        or (n == 16 and (51 <= two <= 55 or 2221 <= four <= 2720))  # Mastercard
        or (n == 15 and two in {34, 37})  # American Express
        or (n == 14 and (300 <= three <= 305 or two in {36, 38, 39}))  # Diners Club
        or (16 <= n <= 19 and (four == 6011 or 644 <= three <= 649 or two in {62, 65} or 3528 <= four <= 3589))
        or (n == 16 and (two in {60, 81, 82} or three == 508))  # RuPay
    )
    return issued and luhn_ok(digits)


# ----------------------------------------------------------------------------- patterns
_SEP = r"(?:[ .+_/-]|%20)"
_CARD_GROUPED = re.compile(
    rf"(?<!\d)(?:"
    rf"\d{{4}}(?P<a>{_SEP})\d{{4}}(?P=a)\d{{4}}(?P=a)\d{{4}}(?:(?P=a)\d{{1,3}}(?![\w/]))?"  # 4-4-4-4, 4-4-4-4-3
    rf"|\d{{4}}(?P<b>{_SEP})\d{{4}}(?P=b)\d{{4}}(?P=b)\d{{2,3}}"  # 4-4-4-2, 4-4-4-3
    rf"|\d{{4}}(?P<c>{_SEP})\d{{6}}(?P=c)\d{{4,5}}"  # 4-6-5 (American Express), 4-6-4 (Diners Club)
    rf"|\d{{8}}(?P<d>{_SEP})\d{{8}}"
    rf")(?!\d)"
)
_LONG_NUMBER = re.compile(r"(?<!\d)(?<!\d\.)(?<!\b0,)\d{14,19}(?!\d)")  # not the decimals of 0.4242424242424242
# US postal tracking: 20 or 22 digits printed in groups of four, starting 91 to 95
_POSTAL = re.compile(r"(?<!\d)9[1-5]\d\d(?: ?\d{4}){4}(?: ?\d\d)?(?!\d)")
_UUID = re.compile(r"(?<![0-9A-Za-z])[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}(?![0-9A-Za-z])")
_AADHAAR_GROUPED = re.compile(  # not a part of a longer number in groups of four
    r"(?<!\d)(?<!\d{4}[ -])[2-9]\d{3}(?P<s>[ -])\d{4}(?P=s)\d{4}(?!\d)(?![ -]\d{4})"
)
_AADHAAR_BARE = re.compile(r"(?<!\d)[2-9]\d{11}(?!\d)")
_SSN_SHAPE = re.compile(r"(?<![\w])(?<!\w[.,-])(?P<a>\d{3})(?P<s>[ .-]?)(?P<g>\d\d)(?P=s)(?P<n>\d{4})(?![\w])(?!-\w)")
_PAN = re.compile(r"(?<![\w])(?<!\w-)[A-Za-z]{3}[ABCFGHLJPTabcfghljpt][A-Za-z]\d{4}[A-Za-z](?![\w])(?!-\w)")
_IBAN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{2}\d{2}(?=[ -]?[A-Za-z0-9]{4})")
_PASSPORT = re.compile(
    # the gaps are bounded: open ones would share a long run of spaces between them in every possible way
    r"\bpassport[\"']?\s{0,8}(?:number|num|no\b\.?|id|#)?[\"']?\s{0,8}(?:is\b|[:=#-])?\s{0,8}[\"']?"
    r"(?P<n>[A-Za-z]{1,2} ?\d{6,8}|\d{8,9})(?![\w])",
    re.IGNORECASE,
)
_DATE = re.compile(r"(?:19|20)\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])$|(?:0[1-9]|[12]\d|3[01])(?:0[1-9]|1[0-2])(?:19|20)\d\d$")

# the name of a number close before it; nothing but a few words may stand between
_BEFORE = 40
_CARD_NAMED = re.compile(r"\b(?:cards?|visa|mastercard|amex|rupay|credit|debit|cc)\b[^\n]*$", re.IGNORECASE)
_SSN_NAMED = re.compile(rf"\b(?:{SSN_WORDS})\b[^\d\n]*$", re.IGNORECASE)
_AADHAAR_NAMED = re.compile(rf"\b(?:{AADHAAR_WORDS}|uidai)\b[^\d\n]*$", re.IGNORECASE)
# a bare "pan" is a kitchen word, so on its own only "PAN" or an argument called pan counts
_PAN_NAMED = re.compile(r"(?:\bPAN\b|^pan:|(?i:\bpan (?:card|number|no)\b|\bpermanent account number\b))[^\d\n]*$")
# one character for one, except characters nobody sees, which go: "4242\u200b4242" is still a card number
_CHARS = {
    **dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad")),
    **dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-"),
    **dict.fromkeys(map(ord, "\u00a0\u2002\u2003\u2007\u2009\u202f"), " "),
}


def _plain(text: str) -> str:
    if "&" in text:
        text = html.unescape(text)
    if not text.isascii():
        text = "".join(str(int(ch)) if ch.isdecimal() and not ch.isascii() else ch for ch in text.translate(_CHARS))
    return text.replace("\t", " ")


def _spans(text: str) -> Iterator[tuple[int, int, str, bool]]:
    """``(start, end, kind, unsure)`` of every number found in plain ``text``."""
    def before(start: int) -> str:
        return text[max(0, start - _BEFORE):start]

    text = _UUID.sub(lambda m: "x" * len(m.group(0)), text)  # digits in a UUID mean nothing; positions stay
    postal = [m.span() for m in _POSTAL.finditer(text)]

    def in_postal(start: int) -> bool:
        i = bisect.bisect_right(postal, (start, len(text) + 1)) - 1  # the last one that starts at or before it
        return i >= 0 and start < postal[i][1]

    pos = 0
    while (m := _CARD_GROUPED.search(text, pos)) is not None:
        end = m.end()
        digits = re.sub(r"\D", "", re.sub("%20", "", m.group(0)))
        if len(digits) > 16 and not _is_card(digits):  # "4242 4242 4242 4242 123": the last group is something else
            tail = len(digits) - 16
            digits, end = digits[:16], end - tail - len(m.group("a") or "")
        if _is_card(digits) and not in_postal(m.start()):
            yield m.start(), end, CARD, False
            pos = end
        else:
            pos = m.start() + 1  # a later group may start the number: "Ref 1234 4242 4242 4242 4242"
    for m in _LONG_NUMBER.finditer(text):
        digits, named = m.group(0), bool(_CARD_NAMED.search(before(m.start())))
        if _is_card(digits) and (named or len(digits) <= 16):
            yield m.start(), m.end(), CARD, not named
    for m in _IBAN.finditer(text):
        end = _iban_end(text, m.start())
        if end:
            yield m.start(), end, IBAN, False
    for m in _AADHAAR_GROUPED.finditer(text):
        if verhoeff_ok(re.sub(r"\D", "", m.group(0))):
            yield m.start(), m.end(), AADHAAR, not _AADHAAR_NAMED.search(before(m.start()))
    for m in _AADHAAR_BARE.finditer(text):
        if verhoeff_ok(m.group(0)) and _AADHAAR_NAMED.search(before(m.start())):
            yield m.start(), m.end(), AADHAAR, False
    for m in _SSN_SHAPE.finditer(text):
        area, group, serial = int(m["a"]), int(m["g"]), int(m["n"])
        if area in {0, 666} or area >= 900 or not group or not serial:
            continue
        named = bool(_SSN_NAMED.search(before(m.start())))
        if named or m["s"] == "-":
            yield m.start(), m.end(), SSN, not named
    for m in _PAN.finditer(text):
        named = bool(_PAN_NAMED.search(before(m.start())))
        if named or (m.group(0)[3] == "P" and m.group(0).isupper()):
            yield m.start(), m.end(), PAN, not named
    for m in _PASSPORT.finditer(text):
        if not _DATE.match(m["n"]):
            yield m.start("n"), m.end("n"), PASSPORT, False


def _iban_end(text: str, start: int) -> int:
    """Where the IBAN starting at ``start`` ends, 0 when it is none. Written in one piece or in groups of four."""
    want = _IBAN_LENGTHS.get(text[start:start + 2].upper())
    if want is None:
        return 0
    for sep in ("", " ", "-"):
        end = start + want + len(sep) * ((want - 1) // 4)
        piece = text[start:end]
        value = "".join(piece[i:i + 4] for i in range(0, len(piece), 5)) if sep else piece
        joins = {piece[i] for i in range(4, len(piece), 5)} if sep else set()
        whole = len(value) == want and value.isascii() and value.isalnum() and joins <= {sep}
        if whole and not text[end:end + 1].isalnum() and iban_ok(value.upper()):
            return end
    return 0


# ----------------------------------------------------------------------------- text and arguments
def _finding(text: str, span: tuple[int, int, str, bool]) -> Finding:
    start, end, kind, unsure = span
    return Finding(kind, re.sub(r"[^A-Za-z0-9]", "", text[start:end])[-4:].upper(), unsure)


def find(text: str) -> list[Finding]:
    """The card, bank and ID numbers in ``text``, each once."""
    plain = _plain(str(text or ""))
    return list(dict.fromkeys(_finding(plain, s) for s in _spans(plain)))


def mask(text: str) -> str:
    """``text`` with the middle of every number found taken out: "Card [card number ending 4242], thanks". For text
    that leaves this computer or is written down before the user said yes. Unchanged when nothing is found."""
    return _mask_after(_plain(str(text or "")), 0) or text


def _mask_after(plain: str, start: int) -> str:
    """Plain text from ``start`` on, masked; what comes before only helps to recognise a number. "" when none is
    found there."""
    out, at = [], start
    for span in sorted(_spans(plain)):
        if span[1] <= start or (span[0] < at and at > start):  # before the part asked for, or inside the one before
            continue
        out += [plain[at:max(at, span[0])], _finding(plain, span).masked]
        at = span[1]
    return "".join(out) + plain[at:] if out else ""


def shorten(text: str, limit: int) -> str:
    """``text`` cut to ``limit`` characters, never through the middle of a number: a cut one isn't recognised any
    more, so its first digits would get past ``mask``."""
    if len(text) <= limit:
        return text
    cut = limit - 3
    if len(_plain(text)) == len(text):
        cut = min([a for a, b, *_ in _spans(_plain(text)) if a < cut < b], default=cut)
    else:  # hidden characters or HTML entities moved the positions: cut the masked text instead
        text = mask(text)
        if len(text) <= limit:
            return text
    return text[:cut].rstrip() + "..."


_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
def _key_words(key: Any) -> str:
    return re.sub(r"[_\-\s]+", " ", _CAMEL.sub(" ", str(key))).strip()


def _as_text(value: Any) -> str | None:
    """A text or whole number as text (``4242424242424242.0`` too, which JSON may turn a number into), else None."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e19:
        return str(int(value))
    return str(value) if isinstance(value, str | int) and not isinstance(value, bool) else None


def _texts(value: Any, key: str = "") -> Iterator[str]:
    """Every text and whole number in a call's arguments, however nested, after the name of its argument, so
    ``{"passport_number": "..."}`` reads "passport number: ..."."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield str(k)  # sent as well, whatever its value is
            yield from _texts(v, _key_words(k))
    elif isinstance(value, list | tuple | set | frozenset):
        for v in value:
            yield from _texts(v, key)
    elif (text := _as_text(value)) is not None:
        yield f"{key}: {text}" if key else text


def find_in(arguments: Any) -> list[Finding]:
    """``find`` over all text arguments of a call."""
    return list(dict.fromkeys(f for text in _texts(arguments) for f in find(text)))


def mask_in(value: Any) -> Any:
    """A copy of a call's arguments with every number found masked, also where the same number stands again without
    the name that gave it away (``{"passport_number": "123456789", "body": "123456789"}``)."""
    known: dict[str, str] = {}
    for text in _texts(value):
        plain = _plain(text)
        for span in _spans(plain):
            known.setdefault(plain[span[0]:span[1]], _finding(plain, span).masked)
    if not known:
        return value
    longest_first = "|".join(re.escape(number) for number in sorted(known, key=len, reverse=True))
    again = re.compile(rf"(?<![A-Za-z0-9])(?:{longest_first})(?![A-Za-z0-9])")
    return _masked(value, "", lambda text: again.sub(lambda m: known[m.group(0)], text))


def _masked(value: Any, key: str, again: Callable[[str], str]) -> Any:
    if isinstance(value, dict):
        return {_masked(k, "", again) if isinstance(k, str) else k: _masked(v, _key_words(k), again) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_masked(v, key, again) for v in value]
    if (said := _as_text(value)) is not None:
        lead, plain = _plain(f"{key}: ") if key else "", _plain(said)
        text = again(_mask_after(lead + plain, len(lead)) or plain)
        return text if text != plain else value
    return value


def warning(findings: list[Finding], doing: str = "sending that") -> str:
    """What was found, as one plain sentence for the approval card, else ""."""
    if not findings:
        return ""
    # "This looks like a card number" when only the look says so: it may be an order number, and the user knows
    unsure = all(f.unsure for f in findings)
    said = [f"what looks like {f}" if f.unsure and not unsure else str(f) for f in findings[:3]]
    if len(findings) > 3:
        said.append(f"{len(findings) - 3} more")
    listed = f"{', '.join(said[:-1])} and {said[-1]}" if len(said) > 1 else said[0]
    return f"This {'looks like' if unsure else 'includes'} {listed}. Sentient always asks before {doing}."


# ----------------------------------------------------------------------------- outgoing calls
def holds_saved_secret(arguments: Any) -> bool:
    """True when the arguments hold a value Sentient keeps in the keychain. **The place to plug in the register of
    known secrets (#178, PR #561):** compare each of ``_texts(arguments)`` with it here. Every outgoing path already
    refuses the call when this says True. Until that register exists there is nothing to compare with."""
    return False


def check(tool: Tool, risk: Risk, arguments: dict | None, ctx: Any = None) -> Check:
    """What every outgoing path does with a call before anything else may let it run: nothing for a call that can't
    send data out (``rules.sends_out``), ``refusal`` for a saved secret, ``warning`` for a card, bank or ID number."""
    if not sends_out(tool, risk, arguments, ctx):
        return Check()
    if holds_saved_secret(arguments):
        return Check(refusal=SECRET_REFUSAL)
    found = find_in(arguments)
    if found and _refused_anyway(tool, arguments, ctx):
        return Check()
    # typing reaches the page's scripts at once, so it asks before that and not when the form is sent (#600)
    typing = tool.plugin == "browser" and tool.name == "browser_type"
    return Check(warning=warning(found, "typing that into a web page" if typing else "sending that"))


def _refused_anyway(tool: Tool, arguments: dict | None, ctx: Any) -> bool:
    """The tool won't do this call whoever says yes (a card number typed into a page), so asking first is no use."""
    if tool.refuses_fn is None:
        return False
    try:
        return bool(tool.refuses_fn(arguments or {}, ctx))
    except Exception:
        return False
