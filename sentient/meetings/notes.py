"""From a meeting's transcript to its notes: a summary, decisions and action items (#160).

A long meeting is read in parts small enough for a local model. Decisions and action items are collected from every
part in code, so a second pass can't lose them; only the summary is written from the parts' summaries.

What the model returns is checked against the transcript in code: an action item or a decision that shares too few
words with it is dropped, and a name or a date that nobody said is left empty. The transcript is other people's words,
so it reaches the model marked as outside content (ADR 0018).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from difflib import SequenceMatcher
from typing import Any

from sentient.agent.prompt import mark_outside
from sentient.agent.toolselect import is_local_model
from sentient.memory.facts import keyword_tokens

PART_CHARS_LOCAL = 6_000
PART_CHARS = 24_000
MAX_ITEMS = 30
GROUNDED = 0.5  # the share of an item's meaningful words that must have been said
ECHO = 0.75  # the share of words a microphone line shares with the call's sound to count as its echo
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_NO_SPACES = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u3040-\u30ff\u3400-\u9fff]")  # Thai, Lao, Burmese, Japanese, Chinese
_YOU = {"you", "me", "i", "user", "the user"}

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
    return [w.lower() for w in _WORD.findall(text or "")]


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
    found = words(value)
    if _NO_SPACES.search(value):
        return value.replace(" ", "") in transcript.replace(" ", "")
    return bool(found) and set(found) <= set(words(transcript))


def grounded(item: str, transcript: str) -> bool:
    if _NO_SPACES.search(item):  # no words to compare: by character
        chars = [c for c in item if c.isalnum()]
        return bool(chars) and sum(c in transcript for c in chars) / len(chars) >= GROUNDED
    tokens = keyword_tokens(item, limit=None) or words(item)
    if not tokens:
        return False
    said = words(transcript)
    # "sending" counts for "send": compared by how they start
    hits = sum(any(w.startswith(t[:5]) if len(t) > 4 else w == t for w in said) for t in tokens)
    return hits / len(tokens) >= GROUNDED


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
            known = user_meant or _said(who, transcript)
        else:  # "I'll do it" could be anybody: only when a line about it says the name
            known = any(
                grounded(what, line) and any(_said(n, line) for n in (names if user_meant else [who]))
                for line in transcript.split("\n")
            )
        who = ("You" if user_meant else who) if known else ""
        actions.append({"what": what, "who": who, "due": due if _said(due, transcript) else "", "task_id": None})
    return {"title": _clean(raw.get("title"), 80), "summary": _clean(raw.get("summary"), 2000),
            "decisions": decisions, "actions": actions}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _unique(items: list[Any], key: Any) -> list[Any]:
    out: list[Any] = []
    for item in items:
        mine = words(key(item))
        if not any(SequenceMatcher(None, mine, words(key(o)), autojunk=False).ratio() > 0.85 for o in out):
            out.append(item)
    return out[:MAX_ITEMS]


async def write_notes(llm: Any, lines: list[dict], user: str = "", others: bool = True) -> dict:
    """``{title, summary, decisions, actions}`` for the meeting. Raises what the model call raises."""
    size = PART_CHARS_LOCAL if is_local_model(llm.model_for("primary")) else PART_CHARS
    system = PROMPT.format(speakers=(TWO_SOUNDS if others else ONE_MICROPHONE).format(user=user or "the user"))
    parts = []
    for text in split(as_text(lines, others), size):
        raw = await llm.complete_json("primary", [
            {"role": "system", "content": system},
            {"role": "user", "content": mark_outside(text, "a meeting")},
        ])
        parts.append(read_part(raw, text, user, others))
    title, summary = parts[0]["title"], parts[0]["summary"]
    if len(parts) > 1:
        summaries = "\n\n".join(f"Part {i}: {p['summary']}" for i, p in enumerate(parts, 1) if p["summary"])
        raw = await llm.complete_json("primary", [
            {"role": "system", "content": MERGE_PROMPT},
            {"role": "user", "content": mark_outside(summaries, "a meeting")},
        ])
        raw = raw if isinstance(raw, dict) else {}
        title = _clean(raw.get("title"), 80) or title
        summary = _clean(raw.get("summary"), 3000) or "\n\n".join(p["summary"] for p in parts if p["summary"])
    return {
        "title": title, "summary": summary,
        "decisions": _unique([d for p in parts for d in p["decisions"]], lambda d: d),
        "actions": _unique([a for p in parts for a in p["actions"]], lambda a: a["what"]),
    }
