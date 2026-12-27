"""The summary of a long chat's older part (#576), stored as plain text in ``sessions.context_summary``.

It has two parts. Code copies the user's own standing instructions word for word into the first one
(``chat_rules.standing_instructions``); no model writes, shortens or reads it. The second is the model's summary of the
rest. Summaries from before this split have no first part and are read as the model's part.
"""

from __future__ import annotations

from collections.abc import Iterable

from sentient.agent.chat_rules import standing_instructions
from sentient.integrations.redact import hide_secrets

INSTRUCTIONS_HEADING = "The user's own instructions, word for word (if two disagree, the later one counts):"
MAX_INSTRUCTIONS_CHARS = 1500  # all of them together; the oldest go first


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
        key = text.casefold().strip(" .!")
        if key and key not in seen:
            seen.add(key)
            newest_first.append(text)
    kept: list[str] = []
    size = 0
    for text in newest_first:
        if len(text) > MAX_INSTRUCTIONS_CHARS:
            continue  # one endless "sentence" is no instruction, and must not push out the real ones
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
