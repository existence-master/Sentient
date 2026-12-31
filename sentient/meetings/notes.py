"""From a meeting's transcript to its notes: a summary, decisions and action items (#160).

A long meeting is read in parts small enough for a local model. Decisions and action items are collected from every
part in code, so a second pass can't lose them; only the summary is written from the parts' summaries.

What the model returns is checked against the transcript in code: an action item or a decision that shares too few
words with it is dropped, and a name or a date that nobody said is left empty. The transcript is other people's words,
so it reaches the model marked as outside content (ADR 0018).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from difflib import SequenceMatcher
from typing import Any

from sentient.agent.prompt import mark_outside
from sentient.agent.toolselect import is_local_model
from sentient.memory.facts import STOPWORDS
from sentient.store.db import new_id

log = logging.getLogger(__name__)

PART_CHARS_LOCAL = 6_000
PART_CHARS = 24_000
GROUNDED = 0.5  # the share of an item's meaningful words that must have been said
ECHO = 0.75  # the share of words a microphone line shares with the call's sound to count as its echo
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_NO_SPACES = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u3040-\u30ff\u3400-\u9fff]")  # Thai, Lao, Burmese, Japanese, Chinese
_YOU = {"you", "me", "i", "user", "the user"}
# First names that are also ordinary words: "I will send it" doesn't name Will.
_ALSO_WORDS = {
    "april", "art", "august", "bill", "chance", "chase", "dawn", "drew", "faith", "frank", "grace", "grant", "guy", "hope",
    "joy", "june", "mark", "max", "may", "miles", "pat", "ray", "rich", "rob", "rose", "sky", "sue", "summer", "will",
}

PROMPT = (
    "You write notes for a meeting transcript. {speakers} Use only what was said. Write in the language of the "
    "transcript. Reply with JSON only:\n"
    '{{"title": "3 to 6 words", "summary": "2 to 5 sentences", "decisions": ["what was agreed"], '
    '"actions": [{{"what": "a task somebody agreed to do", "who": "You, or the name that was said, or empty", '
    '"due": "the day or time that was said, or empty"}}]}}\n'
    "Only list actions somebody said they would do or was asked to do. Empty lists are fine."
)
TWO_SOUNDS = "\"You\" is {user}, who recorded it. \"Others\" is everyone else on the call."
ONE_MICROPHONE = (
    "{user} recorded it. One microphone heard everybody, so nobody knows who said a line. Never guess who promised "
    "something: say what was agreed, and leave \"who\" empty unless the same line says the name."
)
MERGE_PROMPT = (
    "These are the summaries of the parts of one meeting, in order. Write one summary of the whole meeting, in the "
    'same language. Reply with JSON only: {"title": "3 to 6 words", "summary": "3 to 6 sentences"}'
)


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall((text or "").replace("\u2019", "'"))]


def _stems(text: str) -> list[str]:
    """Words without what follows an apostrophe joined to them: "Maya's" and "l'\u00e9quipe" are two words each."""
    return [part for w in words(text) for part in w.split("'")]


def drop_echoes(lines: list[dict]) -> tuple[list[dict], list[dict]]:
    """``(kept, echoes)``: without headphones the microphone hears the call too, so the same sentence is recorded
    twice. A "you" line that mostly repeats what the others said at that moment is an echo."""
    others = [ln for ln in lines if ln["track"] == "others"]
    kept, echoes = [], []
    for ln in lines:
        mine = words(ln["text"])
        near = [w for o in others if o["at_ms"] < ln["end_ms"] + 2000 and o["end_ms"] > ln["at_ms"] - 2000
                for w in words(o["text"])]
        # short answers ("yes, sounds good") are real speech even when somebody else said the same
        if ln["track"] != "you" or len(mine) < 4 or not near:
            kept.append(ln)
            continue
        same = sum(b.size for b in SequenceMatcher(None, mine, near, autojunk=False).get_matching_blocks())
        (echoes if same / len(mine) >= ECHO else kept).append(ln)
    return kept, echoes


def as_text(lines: Iterable[dict], others: bool = True) -> str:
    """``others``: the call's sound was recorded apart, so it is known who said a line."""
    if not others:  # one microphone heard everybody
        return "\n".join(ln["text"] for ln in lines)
    return "\n".join(f"{'You' if ln['track'] == 'you' else 'Others'}: {ln['text']}" for ln in lines)


def split(text: str, size: int) -> list[str]:
    """``text`` in parts of about ``size`` characters, cut between lines."""
    parts: list[str] = []
    part = ""
    for line in text.split("\n"):
        while len(line) > size:  # one very long line
            line, rest = line[:size], line[size:]
            if part:
                parts.append(part)
                part = ""
            parts.append(line)
            line = rest
        if part and len(part) + len(line) + 1 > size:
            parts.append(part)
            part = ""
        part = f"{part}\n{line}" if part else line
    if part:
        parts.append(part)
    return parts


def _clean(value: Any, limit: int) -> str:
    return " ".join(str(value).split())[:limit].strip() if isinstance(value, (str, int, float)) else ""


def _said(value: str, transcript: str) -> bool:
    """Every word of ``value`` was said."""
    found = _stems(value)
    if _NO_SPACES.search(value):
        return value.replace(" ", "") in transcript.replace(" ", "")
    return bool(found) and set(found) <= set(_stems(transcript))


def _named(name: str, text: str) -> bool:
    """``text`` says this person's name, not just a word that looks like it."""
    if not _said(name, text):
        return False
    if name.lower() not in _ALSO_WORDS:
        return True
    # written like a name: spoken to ("Will, can you...") or with a capital inside a sentence
    return any(
        m.group()[0].isupper() and (text[m.end():m.end() + 1] == "," or (before and before[-1] not in ".!?"))
        for m in re.finditer(rf"\b{re.escape(name)}\b", text, re.IGNORECASE)
        for before in [text[: m.start()].rstrip()]
    )


def _share(item: str, transcript: str) -> float:
    """The share of the item's meaningful words that were said."""
    if _NO_SPACES.search(item):  # no words to compare: by character
        chars = [c for c in item if c.isalnum()]
        return sum(c in transcript for c in chars) / len(chars) if chars else 0.0
    every = list(dict.fromkeys(_stems(item)))
    tokens = [t for t in every if len(t) > 2 and t not in STOPWORDS] or every
    if not tokens:
        return 0.0
    said = _stems(transcript)
    # "sending" counts for "send": compared by how they start
    return sum(any(w.startswith(t[:5]) if len(t) > 4 else w == t for w in said) for t in tokens) / len(tokens)


def grounded(item: str, transcript: str) -> bool:
    return _share(item, transcript) >= GROUNDED


def _promised_by(what: str, names: Iterable[str], transcript: str) -> bool:
    """One microphone: the line that says most of the action also says the name. A line about something similar
    ("Priya, can you book the venue?" for "Book the room") is not enough."""
    shares = [(_share(what, line), line) for line in transcript.split("\n")]
    best = max(share for share, _ in shares)
    return best > GROUNDED and any(share == best and any(_named(n, line) for n in names) for share, line in shares)


def read_part(raw: Any, transcript: str, user: str = "", others: bool = True) -> dict:
    """The model's answer for one part, checked against that part."""
    raw = raw if isinstance(raw, dict) else {}
    decisions = [d for d in (_clean(x, 300) for x in _list(raw.get("decisions"))) if d and grounded(d, transcript)]
    actions = []
    names = {user.lower(), user.lower().split()[0]} if user.strip() else set()
    for item in _list(raw.get("actions") or raw.get("action_items")):
        item = item if isinstance(item, dict) else {"what": item}
        what = _clean(item.get("what") or item.get("task"), 300)
        if not what or not grounded(what, transcript):
            continue
        who, due = _clean(item.get("who"), 60), _clean(item.get("due"), 60)
        user_meant = who.lower() in names or who.lower() in _YOU
        if others:
            known = user_meant or _named(who, transcript)
        else:  # "I'll do it" could be anybody: only when the line about it says the name
            known = _promised_by(what, names if user_meant else [who], transcript)
        who = ("You" if user_meant else who) if known else ""
        actions.append({"id": new_id(), "what": what, "who": who, "due": due if _said(due, transcript) else "",
                        "task_id": None})
    return {"title": _clean(raw.get("title"), 80), "summary": _clean(raw.get("summary"), 2000),
            "decisions": decisions, "actions": actions}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


_FILLER = {"the", "a", "an", "and", "to", "of", "is", "are", "be", "this", "that", "please"}


def same_item(a: str, b: str) -> bool:
    """The same words in the same order, small words aside. One other name, number or "not" makes it another item: it is
    better to list something twice than to lose it."""
    mine, theirs = ([w for w in words(x) if w not in _FILLER] or words(x) for x in (a, b))
    return bool(mine) and mine == theirs


def search_terms(query: str) -> list[str]:
    """The words of ``query`` worth looking for, in any script. Where words aren't separated: every two characters."""
    out: list[str] = []
    for w in words(query):
        if _NO_SPACES.search(w):
            out += [w[i : i + 2] for i in range(max(1, len(w) - 1))]
        elif w not in STOPWORDS and (len(w) > 2 or not w.isascii()):
            out.append(w)
    return list(dict.fromkeys(out))


def _unique_decisions(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        if not any(same_item(item, o) for o in out):
            out.append(item)
    return out


def _unique_actions(items: list[dict]) -> list[dict]:
    """The same action from two parts is one; the same work for another person or day is another action."""
    out: list[dict] = []
    for item in items:
        for o in out:
            if same_item(item["what"], o["what"]) and all(
                not item[k] or not o[k] or item[k].lower() == o[k].lower() for k in ("who", "due")
            ):
                o.update({k: o[k] or item[k] for k in ("who", "due")})
                break
        else:
            out.append(item)
    return out


class UnusableAnswer(ValueError):
    """The model answered, but not with notes."""


async def _read(llm: Any, system: str, text: str, user: str, others: bool) -> dict:
    for _ in range(2):  # a small model sometimes gives an empty answer once
        raw = await llm.complete_json("primary", [
            {"role": "system", "content": system},
            {"role": "user", "content": mark_outside(text, "a meeting")},
        ])
        part = read_part(raw, text, user, others)
        if part["summary"] or part["decisions"] or part["actions"]:
            return part
    raise UnusableAnswer


async def _merge(llm: Any, text: str) -> tuple[str, str]:
    raw = await llm.complete_json("primary", [
        {"role": "system", "content": MERGE_PROMPT},
        {"role": "user", "content": mark_outside(text, "a meeting")},
    ])
    raw = raw if isinstance(raw, dict) else {}
    if not (summary := _clean(raw.get("summary"), 2000)):
        raise UnusableAnswer
    return _clean(raw.get("title"), 80), summary


async def _one_summary(llm: Any, summaries: list[str], title: str, size: int) -> tuple[str, str]:
    """The parts' summaries as one, never more at once than the model can read. When that fails they stay as they are:
    the decisions and action items must not be lost with it."""
    try:
        while len(summaries) > 1:
            numbered = "\n".join(f"Part {i}: {s}" for i, s in enumerate(summaries, 1))
            merged = [await _merge(llm, text) for text in split(numbered, size)]
            title = merged[0][0] or title
            summaries = [summary for _, summary in merged]
    except Exception as exc:
        log.warning("meetings: the summaries of %d parts stay apart: %s", len(summaries), type(exc).__name__)
    return title, "\n\n".join(summaries)


async def write_notes(llm: Any, lines: list[dict], user: str = "", others: bool = True) -> dict:
    """``{title, summary, decisions, actions}`` for the meeting. Raises what the model call raises."""
    size = PART_CHARS_LOCAL if is_local_model(llm.model_for("primary")) else PART_CHARS
    system = PROMPT.format(speakers=(TWO_SOUNDS if others else ONE_MICROPHONE).format(user=user or "the user"))
    parts = [await _read(llm, system, text, user, others) for text in split(as_text(lines, others), size)]
    title, summary = await _one_summary(llm, [p["summary"] for p in parts if p["summary"]], parts[0]["title"], size)
    return {
        "title": title, "summary": summary,
        "decisions": _unique_decisions([d for p in parts for d in p["decisions"]]),
        "actions": _unique_actions([a for p in parts for a in p["actions"]]),
    }
