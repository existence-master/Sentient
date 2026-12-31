"""Whose turn is it (#168): what a sound over Sentient's own voice was, and whether the user has finished.

Loudness can't tell the user from an echo of Sentient's voice, or "stop" from "mhm", so these look at the words. Pure
functions and a small timeline; ``VoiceSession`` decides what to do.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

Sound = Literal["user", "echo", "backchannel", "nothing"]

ECHO_SHARE = 0.7  # this much of what was heard is what Sentient was just saying
# How far the estimate of what was playing may be off: clients start late, and words aren't evenly long
EARLY_S, LATE_S = 1.8, 0.8

_WORD_RE = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*")
_SOUND_RE = re.compile(r"(?:m+|h+u*m+|m+h+u*m+|u+h+|u+h+u+h+|m+h*|a+h+|o+h+|a+h*a+|h+u+h+|h+a+|e+h+|w+o+w+)")
_NOD_WORDS = frozenset(
    ["yeah", "yep", "yup", "yes", "ok", "okay", "right", "sure", "exactly", "true", "cool", "nice", "great", "alright", "fine", "indeed", "really", "thanks", "interesting", "perfect", "it's", "that's"]
)
# "you" and "thank you" are also what Whisper makes of a noise
_NOD_PHRASES = frozenset({"i see", "got it", "i got it", "thank you", "of course", "makes sense", "that makes sense", "you", "good"})
_COMMANDS = frozenset(["stop", "wait", "no", "pause", "quiet", "cancel", "enough", "hold"])
_STOPS = frozenset(["stop", "wait", "quiet", "cancel"])  # worth hearing in the middle of an echo
# a sentence that stops on one of these goes on; not "to", "for" or "so", which also end sentences
_OPEN_END = frozenset(["and", "but", "or", "because", "um", "uh", "uhm", "umm", "er", "erm", "the", "a", "an", "my", "if"])


def words(text: str) -> list[str]:
    return [w.replace("\u2019", "'") for w in _WORD_RE.findall(text.lower())]


def is_backchannel(heard: list[str]) -> bool:
    """ "Mhm", "yeah", "okay, right", "I see": the user is listening, not asking for anything."""
    if not heard or len(heard) > 4:
        return False
    rest = [w for w in heard if not _SOUND_RE.fullmatch(w)]
    spelled = _SOUND_RE.fullmatch("".join(heard))  # "M-m-h-m"
    return not rest or bool(spelled) or " ".join(rest) in _NOD_PHRASES or all(w in _NOD_WORDS for w in rest)


def is_echo(heard: list[str], playing: list[str]) -> bool:
    """Whether what was heard is what Sentient was saying at that moment."""
    if not heard or not playing:
        return False

    def share(a: Sequence[str], b: Sequence[str], run: int) -> float:
        """How much of ``a`` is in ``b`` in pieces of at least ``run``: single words or letters match by chance."""
        blocks = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
        return sum(m.size for m in blocks if m.size >= run) / len(a)

    if share(heard, playing, min(2, len(heard))) >= ECHO_SHARE:
        return True
    letters = "".join(heard)  # "light houses" for "lighthouses"
    return len(letters) >= 8 and share(letters, "".join(playing), 5) >= ECHO_SHARE


def stop_word(heard: list[str], playing: list[str]) -> int | None:
    """Where a "stop" that Sentient didn't say itself is, in between its own words."""
    for i, w in enumerate(heard):
        if w in _STOPS and not any(SequenceMatcher(None, w, p).ratio() > 0.8 for p in playing):  # "top", "stops"
            return i
    return None


def without_echo(text: str, playing: list[str]) -> str:
    """What the user said after, or in the middle of, Sentient's own voice in the same breath."""
    spoken = list(_WORD_RE.finditer(text))
    heard = [m[0].lower().replace("\u2019", "'") for m in spoken]
    stop = stop_word(heard, playing)
    if stop and is_echo(heard, playing) and (not heard[stop + 1:] or is_echo(heard[stop + 1:], playing)):
        return spoken[stop][0].capitalize() + "."
    # only an echo that starts the breath: "Book the room on the second floor" is the user's own, from the first word
    first = SequenceMatcher(None, heard, playing, autojunk=False).get_matching_blocks()[0]
    end = first.size if first.a == 0 and first.size >= 3 else 0
    return text[spoken[end].start():] if 0 < end < len(spoken) else text


def is_command(heard: list[str]) -> bool:
    """ "Stop", "wait", "no": short, and worth stopping for at once."""
    return 0 < len(heard) <= 2 and heard[0] in _COMMANDS


def what_was_it(text: str, playing: list[str], *, asked: bool) -> Sound:
    """``playing``: the words Sentient was saying meanwhile. ``asked``: it was asking something, so "yes" is an answer."""
    heard = words(text)
    if not heard:
        return "nothing"
    if is_command(heard) and not asked:
        return "user"  # better to stop once for nothing than not to stop
    if is_echo(heard, playing):
        return "echo" if stop_word(heard, playing) is None else "user"
    return "backchannel" if not asked and is_backchannel(heard) else "user"


def stops_mid_thought(text: str) -> bool:
    """ "Remind me to call Ana and..." isn't finished."""
    heard = words(text)
    return bool(heard) and (heard[-1] in _OPEN_END or text.rstrip().endswith(("...", "\u2026")))


@dataclass
class _Said:
    start: float
    end: float
    text: str


class Spoken:
    """What the client is playing, estimated from when each piece was sent and how long it is."""

    def __init__(self) -> None:
        self._said: deque[_Said] = deque(maxlen=60)
        self.until = 0.0

    def add(self, text: str, duration_s: float, now: float) -> None:
        start = max(self.until, now)
        self.until = start + duration_s
        if text:
            self._said.append(_Said(start, self.until, text))

    def stop(self, now: float) -> None:
        """The client went quiet: what hadn't been played never will be."""
        self.until = min(self.until, now)
        while self._said and self._said[-1].start >= now:
            self._said.pop()
        if self._said and self._said[-1].end > now:
            last = self._said[-1]
            said = last.text.split()
            share = (now - last.start) / max(0.001, last.end - last.start)
            heard = " ".join(said[: max(1, round(len(said) * share))])
            self._said[-1] = _Said(last.start, now, heard + ("?" if "?" in last.text else ""))  # still a question

    def playing(self, now: float) -> bool:
        """Whether Sentient's voice is; a chime isn't one."""
        return bool(self._said) and now < self._said[-1].end

    def words(self, start: float, end: float, *, whole: bool = False) -> list[str]:
        """The words played between two moments, with room for an estimate that is off. ``whole``: every word of the
        sentences played then."""
        out: list[str] = []
        for s in self._said:
            said = words(s.text)
            step = (s.end - s.start) / max(1, len(said))
            if whole and s.end >= start - EARLY_S and s.start <= end + LATE_S:
                out += said
                continue
            out += [w for i, w in enumerate(said) if s.start + (i + 1) * step >= start - EARLY_S and s.start + i * step <= end + LATE_S]
        return out

    def asked(self, now: float) -> bool:
        """Whether one of the last two sentences played was a question."""
        begun = [s.text for s in self._said if s.start <= now]
        return any("?" in t for t in begun[-2:])
