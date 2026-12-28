"""The summary of a long chat's older part (#576), stored as plain text in ``sessions.context_summary``.

It has two parts. Code copies the user's own standing instructions word for word into the first one
(``chat_rules.standing_instructions``); no model writes, shortens or reads it. The second is the model's summary of the
rest. Summaries from before this split have no first part and are read as the model's part.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from sentient.agent.chat_rules import standing_instructions
from sentient.integrations.redact import hide_secrets

INSTRUCTIONS_HEADING = "The user's own instructions, word for word (if two disagree, the later one counts):"
MAX_INSTRUCTIONS_CHARS = 1500  # all of them together; the oldest go first

SECTIONS = ("Goal", "Decisions", "Facts and names", "Open questions", "Promises")
MAX_REST_CHARS = 4000  # a model that runs on is cut, so its text can't crowd out the chat

SYSTEM = """Update the running summary of a conversation. Answer with exactly these five lines and nothing else:
Goal: what the user wants to get done
Decisions: what was decided
Facts and names: names, dates, numbers and places
Open questions: what is still unanswered
Promises: what the assistant said it will do
Keep what still matters from the current summary. Write "none" where there is nothing. Max 250 words."""

_HEADING = re.compile(
    r"^[\s>#*\-\d.]*(goal|decisions?|facts(?: and names| & names)?|open questions?|promises?)\s*\**\s*(?::|$)\s*\**\s*",
    re.IGNORECASE,
)
_BY_FIRST_WORD = {name.split()[0].lower().rstrip("s"): name for name in SECTIONS}
_NOTHING = re.compile(r"[\s\-*]*(none|n/a|nothing|\(none\))?[\s.]*", re.IGNORECASE)


def _sections(text: str) -> dict[str, str]:
    """The model's lines by heading, tolerant of Markdown and of lists under a heading. Empty when it used none."""
    found: dict[str, list[str]] = {}
    current = ""
    for line in text.splitlines():
        if m := _HEADING.match(line):
            current = _BY_FIRST_WORD[m.group(1).split()[0].lower().rstrip("s")]
            line = line[m.end():]
        if current:
            found.setdefault(current, []).append(line.strip())
    return {name: " ".join(" ".join(lines).split()) for name, lines in found.items()}


def tidy(answer: str, previous: str = "") -> str:
    """The model's part from its ``answer``: the fixed headings when it used at least two of them, else its text as it
    is. A heading it left out keeps what ``previous`` had. "" when the answer holds nothing, so the caller keeps the
    turns and tries again."""
    answer = (answer or "").strip()
    new = _sections(answer)
    if len(new) < 2:
        return "" if _NOTHING.fullmatch(answer) else answer[:MAX_REST_CHARS]
    if all(_NOTHING.fullmatch(text) for text in new.values()):
        return ""
    old = _sections(previous)
    merged = {name: new.get(name, old.get(name, "")) for name in SECTIONS}
    return "\n".join(f"{n}: {t}" for n, t in merged.items() if not _NOTHING.fullmatch(t))[:MAX_REST_CHARS]


def from_messages(messages: Iterable[str], *, hide_codes: bool = True) -> list[str]:
    """The standing instructions in the user's own ``messages``, oldest first. The caller leaves out what another app
    or another person wrote."""
    found: list[str] = []
    for text in messages:
        found.extend(standing_instructions(hide_secrets(text) if hide_codes else text))
    return found


def merge(*groups: Iterable[str]) -> list[str]:
    """Instructions oldest first without repeats (a repeated one counts as said last), within the size cap: the
    oldest are dropped first, and none is ever shortened."""
    newest_first: list[str] = []
    seen: set[str] = set()
    for text in reversed([t for group in groups for t in group]):
        if text.strip() and text not in seen:  # exactly the same words: /data/Foo and /data/foo are two things
            seen.add(text)
            newest_first.append(text)
    kept: list[str] = []
    size = 0
    for text in newest_first:
        if len(text) > MAX_INSTRUCTIONS_CHARS:
            continue  # one endless "sentence" is most likely pasted text, and must not push out the real ones
        size += len(text)
        if size > MAX_INSTRUCTIONS_CHARS:
            break
        kept.append(text)
    return kept[::-1]


def split(summary: str | None) -> tuple[list[str], str]:
    """(instructions, the model's part) of a stored summary."""
    text = (summary or "").strip()
    if not text.startswith(INSTRUCTIONS_HEADING):
        return [], text
    block, _, rest = text[len(INSTRUCTIONS_HEADING):].partition("\n\n")
    return [line[2:] for line in block.splitlines() if line.startswith("- ")], rest.strip()


def join(instructions: list[str], rest: str) -> str:
    # the heading in the model's text would make its own lines look like the user's words
    rest = rest.replace(INSTRUCTIONS_HEADING, "").strip()
    if not instructions:
        return rest
    return "\n".join([INSTRUCTIONS_HEADING, *(f"- {t}" for t in instructions)]) + (f"\n\n{rest}" if rest else "")
