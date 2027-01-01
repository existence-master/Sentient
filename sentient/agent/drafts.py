"""Text the assistant wrote for the user, told apart from what it says itself (#492).

In "Hi Nisha, I emailed you the invoice yesterday. Best, Maya" the "I" is the user, so it is never Sentient's claim
that it sent something. ``own_words`` returns a reply with such drafts blanked out, for the checks in
``sentient.agent.outcomes`` that correct a false claim. Code only, no model call. A draft is:

- quoted text that holds a claim, a block quote or a code fence;
- text from a greeting ("Hi Priya,") or a "Subject:" line to its sign-off, a horizontal rule or the end;
- text a line ending in a colon offers ("Here's a draft:", "You could say:"), to the same ends;
- the whole reply, when the user asked for a text and none of the shapes above is there, unless a call that does what
  the claim says was tried this turn and didn't work.

A draft with no clear end can be followed by Sentient's own line ("I've sent it to Priya."). ``_own_line`` finds the
clear cases; anything it isn't sure about stays part of the draft, since a wrong correction of a true reply costs more
trust than a missed one.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

SENDS = frozenset({"email", "message"})

_FENCE = re.compile(r"^\s*(```|~~~)")
_RULE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,}|(?:- ){2,}-|\u2014{2,})\s*$")
# list and emphasis marks around a line: "**Subject:** Invoice", "1. Hi Priya,"
_MARKS = re.compile(r"^\s*(?:(?:[-*\u2022]|\d+[.)]|#+)\s+)?[*_]*|[*_]+(?=[\s:,]|$)")

_SUBJECT = re.compile(r"^subject(?:\s+line)?\s*:", re.I)
_GREETING = re.compile(
    r"^(?:hi+|hello|hey+|hiya|dear|good\s+(?:morning|afternoon|evening)|greetings|namaste|namaskar|"
    r"\u0928\u092e\u0938\u094d\u0924\u0947|\u0928\u092e\u0938\u094d\u0915\u093e\u0930|\u092a\u094d\u0930\u093f\u092f)"
    r"(?=[\s,!:]|$)(?P<who>\s*(?:(?:dr|mrs?|ms|prof)\.)?[^\n,!:.?\u2013\u2014]{0,40}?)\s*(?P<end>[,!:\u2013\u2014]|$)",
    re.I,
)
_NO_ONE = {"", "there", "again"}  # "Hi there!" can be Sentient greeting the user
_SIGN_OFF = re.compile(
    r"^(?i:(?:(?:kind|best|warm|warmest|many)\s+)?(?:regards|wishes|thanks)|best|thanks(?:\s+(?:again|so much|a lot|"
    r"and regards))?|thank you|thx|cheers|sincerely|yours(?:\s+\w+)?|respectfully|love|take care|talk soon|"
    r"see you(?:\s+\w+)?|with (?:thanks|regards|love)|dhanyavaad|shukriya)\s*[,.!]?"
    r"(?P<name>\s*[\u2013\u2014-]?\s*(?:\[[^\]]+\]|[A-Z][\w'.-]*(?:\s+[A-Z][\w'.-]*){0,2}))?\s*$"
)
_POSTSCRIPT = re.compile(r"^p\.?\s?s\b", re.I)

# a line that offers a text: "Here's a draft:", "Option 2:", "You could say:"
_OFFERS = re.compile(
    r"\b(?:drafts?|versions?|options?|wording|re-?word(?:ed|ing)|re-?phrased|re-?written|re-?write|translat\w+|"
    r"templates?|copy(?:[- ](?:and[- ])?paste)?|paste)\b|"
    r"\b(?:could|can|might|may)\s+(?:just\s+|simply\s+)?(?:say|write|send|reply|use|go with|try)\b|"
    r"\b(?:how about|something like|try this|say this)\b",
    re.I,
)
_HERE_IS_THE_TEXT = re.compile(
    r"^here(?:'s| is)\b.*\b(?:e-?mail|message|reply|letter|follow-?up|captions?|cover note|out[- ]of[- ]office|auto-?reply)\b", re.I
)
# these also head Sentient's report of its own work ("Email:", "Here's an update:"), so they only count when a text
# was asked for
_MAY_OFFER = re.compile(
    r"\b(?:e-?mail|message|reply|letter|follow-?up|updates?|notes?|texts?|posts?|response|summary|paragraph|line|"
    r"out[- ]of[- ]office)\b|^here(?:'s| is| you go)\b", re.I
)
_REPORTS = re.compile(r"\bi(?:'ve| have)?\s+(?:just\s+)?(?:did|done|sent|saved|created|made|finished)\b", re.I)
_INLINE_OFFER = re.compile(r"^(?P<lead>[^:\n]{3,90}):[*_]*\s+(?P<text>\S.*)$")

# the user asked for a text
_TEXT_NOUN = (
    r"(?:e-?mails?|messages?|msgs?|notes?|repl(?:y|ies)|responses?|texts?|letters?|posts?|(?:status\s+)?updates?|captions?|"
    r"follow-?ups?|invit(?:e|ation)s?|announcements?|out[- ]of[- ]office|ooo|auto-?repl(?:y|ies)|whatsapps?|sms|dms?|"
    r"tweets?|summar(?:y|ies)|blurbs?|bios?|apolog(?:y|ies)|reminders?|lines?|sentences?|paragraphs?|toasts?|speech|"
    r"wish(?:es)?|statements?|something)"
)
_ASKS_FOR_TEXT = re.compile(
    rf"\b(?:write|draft|compose|word|phrase|prepare|come up with|give me|help me with)\b[^.!?\n]{{0,60}}?\b{_TEXT_NOUN}\b|"
    # a change to the text before it: "make it shorter", "add that I booked the room"
    r"\bmake\s+(?:it|this|that)\s+(?:a\s+(?:bit|little)\s+)?(?:sound|short|long|more|less|friendl|formal|polite|casual|warm)\w*|"
    r"\b(?:add|mention|include)\s+(?:that\s+)?(?:i|we)(?:'ve|'m|'ll)?\b",
    re.I,
)
# the text comes with the request, so any claim in the answer can come from it
_ASKS_FOR_REWRITE = re.compile(
    r"\b(?:re-?word|re-?phrase|re-?write|paraphrase|proof-?read|polish|translate|shorten|likh\w*)\b|"
    r"\bfix\s+(?:the|my|this)\s+(?:grammar|spelling|wording|english)\b|"
    r"\b(?<!\ba )(?<!\bthe )(?:reply|respond|answer)\s+(?:to|for|back)\b|"
    r"\bhow\s+(?:do|should|would|can|could)\s+i\s+(?:say|word|phrase|put|reply|respond|answer|write)\b|"
    r"\bwhat\s+(?:should|can|do|could)\s+i\s+(?:say|write|reply|respond|answer|text)\b",
    re.I,
)
_ASKS_WHETHER = re.compile(r"^\s*(?:did|have|has|had|was|were|when|why|who)\b", re.I)  # "Did you write the email?"

_OPENING = ("\"", "\u201c")
_QUOTED = r"\"[^\"]*\"|\u201c[^\u201d]*\u201d"
_THEN = r"(?:^|[.!?,;]\s*|\b(?:and|then|please|also)\s+)"
_THING = r"(?:it|this|that|them|him|her|(?:the|a|an|my|our)\s+\w+|to\b|[A-Z]\w+)"
# the user also asked for the action itself: "... and send it", "... then add it to my calendar"
_ASKS_TO_ACT: dict[str, re.Pattern] = {
    **dict.fromkeys(SENDS, re.compile(rf"{_THEN}(?:send|e-?mail|mail|text|message|post|forward|dm|share)\s+{_THING}", re.I)),
    "file": re.compile(rf"{_THEN}(?:save|store|put|export)\s+{_THING}|\b(?:to|in|into|as)\s+(?:a|the)\s+file\b|"
                       r"\bwrite\s+(?:\S+\s+){0,4}?(?:files?\b|\S+\.(?:md|txt|docx?|pdf|csv|html)\b)", re.I),
    "event": re.compile(rf"{_THEN}(?:add|put|book|schedule|create|set up)\s+(?!that\s+(?:i|we)\b){_THING}", re.I),
    "home": re.compile(rf"{_THEN}(?:turn|switch|set|run|lock|unlock|open|close)\s+(?:on\b|off\b|{_THING})", re.I),
    "click": re.compile(rf"{_THEN}(?:click|press|tap)\b", re.I),
    "purchase": re.compile(rf"{_THEN}(?:buy|order|book|reserve|pay\s+for|purchase)\s+{_THING}", re.I),
    "memory": re.compile(rf"{_THEN}(?:remember|save|note|keep)\b", re.I),
}
_MENTIONS_SENDING = re.compile(r"\b(?:sen[dt]|sending|e-?mailed|mailed|messaged|texted|shared?|forward(?:ed)?|post(?:ed)?)\b", re.I)
_SENT = re.compile(r"\b(?:sent|e-?mailed|mailed|messaged|posted|delivered)\b", re.I)
_MESSAGE_ITSELF = r"(?:the|your)\s+(?:\w+\s+)?(?:e-?mail|message|reply|response|note|text|letter|draft|update|follow-?up|invit\w+)"
_OWN_SEND = re.compile(
    r"\b(?:i|we)(?:'ve|\s+have)?\s+(?:\w+\s+){0,2}?(?:sent|e-?mailed|mailed|messaged|posted|delivered)\b(?P<rest>[^.!?\n]*)|"
    rf"\b(?P<what>it|this|that|{_MESSAGE_ITSELF})(?:'s|\s+has|\s+was|\s+is)\s+(?:been\s+)?(?:\w+\s+)?(?:sent|e-?mailed|mailed|"
    r"posted|delivered)\b(?P<passive_rest>[^.!?\n]*)",
    re.I,
)
_ITSELF = re.compile(rf"^\s*(?:it|this|that|{_MESSAGE_ITSELF})\b", re.I)
_MESSAGE_ITSELF_START = re.compile(rf"^\s*{_MESSAGE_ITSELF}\b", re.I)
_RECIPIENT = re.compile(
    r"\b(?i:to|for|tell|text|message|email|write|send|draft)\s+(?:(?:my|the|our)\s+([a-z]\w+)|([A-Z]\w+))(?!['\w])|"
    r"\b(?i:e-?mail|message|msg|note|reply|text|letter|whatsapp|dm|follow-?up|update)\s+to\s+([a-z]\w+)(?!['\w])|"
    r"\b(?i:reply|respond|answer)\s+to\s+([A-Z]\w+)'s\b"  # "reply to Arjun's email"
)
_NOT_PEOPLE = {
    "the", "my", "our", "a", "an", "me", "this", "that", "it", "say", "send", "tell", "ask", "email", "message", "reply",
    "note", "text", "letter", "draft", "invoice", "file", "calendar", "whatsapp", "telegram", "slack",
}


def _plain(line: str) -> str:
    return _MARKS.sub("", line).strip().replace("\u2019", "'")


def _own_request(request: str) -> str:
    """The user's instruction without the text they pasted or quoted into it."""
    return re.split(r":(?:\s|$)|\n", re.sub(_QUOTED, " ", request.strip()), maxsplit=1)[0]


def asks_for_text(request: str) -> bool:
    """True when the user asks for a text of their own: write, draft, reword, translate or reply for them."""
    if _ASKS_WHETHER.search(request):
        return False
    return bool(_ASKS_FOR_TEXT.search(request) or _ASKS_FOR_REWRITE.search(request))


def _recipients(request: str) -> set[str]:
    """Who the text is for: "Priya" in "write a message to Priya saying ...". What it should say doesn't count."""
    head = re.split(
        r"\b(?:saying|says?|that|telling|mentioning|letting|asking|because|about)\b", _own_request(request), maxsplit=1
    )[0]
    people = set()
    for match in _RECIPIENT.finditer(head):
        who = next(g for g in match.groups() if g)
        # a group can be named in a text to itself ("Reword my note to the team: I sent it to the team"): can't tell.
        # A person is "you" there.
        again = len(re.findall(rf"\b{re.escape(who)}\b", request, re.I)) > 1 and _SENT.search(request)
        if who[0].isupper() or not again:
            people.add(who.lower())
    return people - _NOT_PEOPLE


class _Reader:
    """One reply read for one kind of claim."""

    def __init__(
        self, lines: list[str], kind: str, claim: re.Pattern, requests: Sequence[str], user_name: str, failed: bool
    ) -> None:
        self.lines = lines
        self.plain = [_plain(line) for line in lines]
        self.kind = kind
        self.claim = claim
        self.failed = failed
        self.requests = [r.replace("\u2019", "'") for r in requests if r and r.strip()]
        self.asked = any(asks_for_text(r) for r in self.requests)
        self.names = {w.lower() for w in re.findall(r"\w+", user_name or "")}
        self.people = set().union(*(_recipients(r) for r in self.requests)) if self.requests else set()
        self.act = any(_ASKS_TO_ACT[kind].search(re.sub(_QUOTED, " ", r)) for r in self.requests)
        self.kept: dict[int, str] = {}  # line number of drafted text -> what stays of the line

    def read(self) -> dict[int, str]:
        """The lines that are drafted text, each with what is left of it."""
        i, found = 0, False
        while i < len(self.lines):
            end = self._structured(i)
            if end is None:
                i += 1
                continue
            found = True
            i = end
        if not found and self.asked and not self.failed:
            self._open_draft(0, len(self.lines), first_too=True)
        return self.kept

    def _structured(self, i: int) -> int | None:
        """Marks the draft that starts at line ``i``; the line after it, or None when none starts there."""
        line, plain = self.lines[i], self.plain[i]
        if fence := _FENCE.match(line):
            end = i + 1
            while end < len(self.lines) and not self.lines[end].lstrip().startswith(fence.group(1)):
                end += 1
            return self._mark(i, end + 1)
        if line.lstrip().startswith(">"):
            return self._mark(i, i + 1)
        if _SUBJECT.match(plain) or self._greets(plain):
            return self._to_its_end(i)
        if plain.startswith(_OPENING) and (end := self._quote(i)) is not None:
            return end
        if self._heads(i):
            start = self._next_text(i + 1)
            if start is None:
                return None
            text = self.plain[start]
            if _FENCE.match(self.lines[start]) or self.lines[start].lstrip().startswith(">") or _SUBJECT.match(text):
                return start  # its own shape says where it ends
            if text.startswith(_OPENING) and (end := self._quote(start)) is not None:
                return end
            return self._to_its_end(start)
        if (inline := _INLINE_OFFER.match(plain)) and self._offers(inline["lead"]):
            if inline["text"].startswith(_OPENING):
                return None  # the quotation marks say where it ends
            # "Out of office: 3 to 7 January" is only the first line of a text that was asked for
            goes_on = self.asked or self._greets(inline["text"])
            end = self._to_its_end(i) if goes_on else self._mark(i, i + 1)
            self.kept[i] = f"{inline['lead']}:."  # "I sent this message: ..." is still Sentient's claim
            return end
        return None

    def _mark(self, start: int, end: int) -> int:
        end = min(end, len(self.lines))
        self.kept.update(dict.fromkeys(range(start, end), "."))  # a full stop keeps the sentences around it apart
        return end

    def _next_text(self, i: int) -> int | None:
        return next((n for n in range(i, len(self.lines)) if self.plain[n]), None)

    def _greets(self, plain: str) -> bool:
        """True for a greeting that opens a draft: not one to the user, nor a bare "Hi!" nobody asked to write."""
        match = _GREETING.match(plain)
        if match is None or not (match["end"] or match["who"].strip()):
            return False
        who = match["who"].strip().lower()
        if len(who.split()) > 4 or re.match(r"(?:i|we)\b", who):  # "Hi I've sent it"
            return False
        return self.asked or not (who in _NO_ONE or set(re.findall(r"\w+", who)) <= self.names)

    def _greeted(self, plain: str) -> None:
        """Notes who a draft is for, from its greeting."""
        if self._greets(plain) and (greeting := _GREETING.match(plain)) is not None:
            self.people |= {w.lower() for w in re.findall(r"\w+", greeting["who"])} - {"there", "all", "again"}

    def _heads(self, i: int) -> bool:
        """True for a line that offers the text under it: "Here's a draft:"."""
        return self.plain[i].endswith(":") and self._offers(self.plain[i])

    def _offers(self, plain: str) -> bool:
        if _OFFERS.search(plain):
            return True
        if _REPORTS.search(plain):  # "Here's what I did with the email:"
            return False
        return bool(_HERE_IS_THE_TEXT.search(plain) or (self.asked and _MAY_OFFER.search(plain)))

    def _quote(self, start: int) -> int | None:
        """A paragraph in quotation marks, maybe over several lines; None when they never close."""
        close = "\"" if self.plain[start][0] == "\"" else "\u201d"
        for n in range(start, len(self.lines)):
            text = self.plain[n][1:] if n == start else self.plain[n]
            if close in text:
                if text.rstrip(".,").index(close) == len(text.rstrip(".,")) - 1:
                    return self._mark(start, n + 1)
                return None if n == start else self._mark(start, n) + 1  # it goes on after the closing mark
        return None

    def _to_its_end(self, start: int) -> int:
        """Marks a draft from its first line to its sign-off or a horizontal rule, or else to the end of the reply."""
        self._greeted(re.sub(r"^[^:]{3,90}:\s+", "", self.plain[start]))
        signed = None  # the last one with a name: "Thanks!" can also open a message
        for n in range(start + 1, len(self.lines)):
            self._greeted(self.plain[n])  # under a subject line
            if _RULE.match(self.lines[n]):
                if all(_SUBJECT.match(text) for text in self.plain[start:n] if text):
                    continue  # a rule under the subject line
                return self._mark(start, n + 1 if signed is None else self._after_sign_off(signed + 1))
            if signed is not None and (_SUBJECT.match(self.plain[n]) or self._greets(self.plain[n])):
                break  # another draft
            if len(self.plain[n].split()) <= 6 and self._heads(n) and not self.claim.search(self.plain[n]):
                if signed is not None:
                    break
                return self._mark(start, n)  # "Option 2:"
            sign_off = _SIGN_OFF.match(self.plain[n])
            if sign_off and (sign_off["name"] or self._signature_after(n + 1) is not None):
                signed = n
        if signed is not None:
            return self._mark(start, self._after_sign_off(signed + 1))
        return self._open_draft(start, len(self.lines))

    def _after_sign_off(self, i: int) -> int:
        """Past the name under a sign-off, a title or phone number below it, and a "P.S."."""
        if (first := self._signature_after(i)) is not None:
            i = first + 1
            while i < len(self.lines) and self.plain[i] and self._is_signature(i):
                i += 1
        extra = self._next_text(i)
        if extra is not None and _POSTSCRIPT.match(self.plain[extra]):
            i = extra + 1
            while i < len(self.lines) and self.plain[i]:
                i += 1
        return i

    def _signature_after(self, i: int) -> int | None:
        """The line with the name under a sign-off that ends before line ``i``."""
        n = self._next_text(i)
        return n if n is not None and n <= i + 1 and self._is_signature(n) else None

    def _is_signature(self, i: int) -> bool:
        text = self.plain[i]
        return (
            len(text.split()) <= 6 and text[-1:] not in {".", "!", "?", ":"} and not self.claim.search(text)
            and not re.match(r"(?:i|we|it|the)\b", text, re.I)
        )

    def _open_draft(self, start: int, end: int, *, first_too: bool = False) -> int:
        """Marks a draft that nothing closes, except lines after it that are clearly Sentient's own."""
        texts = [n for n in range(start, end) if self.plain[n]]
        for n in range(start, end):
            alone = first_too and len(texts) == 1
            if texts and (n != texts[0] or first_too) and self._own_line(n, last=n == texts[-1], alone=alone):
                continue
            self.kept[n] = "."
        return end

    def _to_them(self, rest: str) -> bool:
        """True when what follows "sent" names who the text is for: "it to Priya", "your landlord the message"."""
        return any(
            re.search(rf"(?:^|\bto)\s+(?:your\s+|the\s+|my\s+)?{re.escape(who)}\b(?!')", rest, re.I) for who in self.people
        )

    def says_it_was_sent(self, sentence: str) -> bool:
        """True for "I've sent it to Priya" when the text was written for Priya."""
        return any(
            self._to_them(claim["rest"] or claim["passive_rest"] or "")
            and (claim["what"] is not None or _ITSELF.match(claim["rest"]))
            for claim in _OWN_SEND.finditer(sentence)
        )

    def _own_line(self, n: int, *, last: bool, alone: bool) -> bool:
        """True for Sentient's own line around a draft: "I've sent it to Priya." A draft to Priya says "you"."""
        text = self.plain[n]
        if self._greets(text):
            return False
        if self.kind not in SENDS:
            # the user asked for the action too, and never told it to write that it was done
            act = _ASKS_TO_ACT[self.kind]
            told = any(_ASKS_FOR_REWRITE.search(r) or self.claim.search(act.sub(" ", r)) for r in self.requests)
            return last and self.act and not told
        for claim in _OWN_SEND.finditer(text):
            rest = (claim["rest"] if claim["rest"] is not None else claim["passive_rest"]) or ""
            if self._to_them(rest):
                return True
            itself = claim["what"] is not None or _ITSELF.match(rest)
            if itself and last and (self.act or self.failed):
                return True
            named = claim["what"] or rest
            if (
                alone
                and _MESSAGE_ITSELF_START.match(named)
                and not any(_ASKS_FOR_REWRITE.search(r) or _MENTIONS_SENDING.search(r) for r in self.requests)
            ):
                return True  # asked only to write it, and the whole answer is that "the email" was sent
        return False


def _blank_quotes(text: str, claim: re.Pattern) -> str:
    """Quoted text that holds a claim, blanked. A quoted name or title (a file, an event) is left in: it is what a
    claim around it is about."""
    return re.sub(
        r"(?<![\w\"])(?:\"[^\"\n]+\"|\u201c[^\u201d]+\u201d)(?!\w)",
        lambda m: "\"\u2026\"" if len(m.group(0).split()) > 2 and claim.search(m.group(0)) else m.group(0),
        text,
    )


def _read(
    text: str, kind: str, claim: re.Pattern, requests: Sequence[str], user_name: str, failed: bool
) -> tuple[_Reader, str]:
    lines = text.split("\n")
    reader = _Reader(lines, kind, claim, requests, user_name, failed)
    kept = reader.read()
    return reader, _blank_quotes("\n".join(kept.get(n, line) for n, line in enumerate(lines)), claim)


def own_words(
    text: str, kind: str, claim: re.Pattern, requests: Sequence[str] = (), *, user_name: str = "", failed: bool = False
) -> str:
    """``text`` without what was drafted for the user, for checking claims of ``kind`` (an outcome kind, "click" or
    "memory"), which ``claim`` finds. ``requests`` are the user's messages this turn; ``failed`` is True when a call of
    that kind was tried this turn and failed or was declined."""
    if not text or not claim.search(text):
        return text
    return _read(text, kind, claim, requests, user_name, failed)[1]


def says_it_was_sent(
    text: str, claim: re.Pattern, requests: Sequence[str] = (), *, user_name: str = "", failed: bool = False
) -> list[str]:
    """Sentient's own sentences that say the text it wrote went to the person it was for ("I've sent it to Priya.")."""
    if not text or not claim.search(text):
        return []
    reader, own = _read(text, "message", claim, requests, user_name, failed)
    own = own.replace("\u2019", "'")
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", own) if reader.says_it_was_sent(s)]
