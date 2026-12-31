"""Tools for looking up the meetings the user recorded (#160). Read only. Their text is what other people said, so it
is outside content (ADR 0018)."""

from __future__ import annotations

from typing import Any

from sentient.meetings import notes
from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool
from sentient.tools.builtin.files_tool import fit_part, part_budget


def _service(ctx: ToolContext) -> Any:
    return getattr((getattr(ctx, "extra", None) or {}).get("app"), "meetings", None)


@tool("meeting_search", risk=Risk.read, untrusted_output=True)
async def meeting_search(ctx: ToolContext, query: str = "", limit: int = 5) -> dict:
    """Look up the user's recorded meetings and calls: what was said, agreed or decided, and who has to do what.
    `query` is a name, topic or word from the meeting; leave it empty for the latest meetings.
    Each result has the meeting's `date`, `summary`, `decisions`, `actions` and matching lines in `said`. For the whole
    conversation, call meeting_read with its `id`."""
    svc = _service(ctx)
    if svc is None:
        return {"error": "Looking up meetings isn't available right now."}
    found = await svc.search(query, max(1, min(int(limit or 5), 10)))
    if not found:
        return {"meetings": [], "note": "No recorded meeting mentions that. Try another word, or an empty query."}
    return {"meetings": [
        {
            "id": m["id"], "title": m["title"] or "Untitled meeting", "date": m["started_at"],
            # with one microphone a small model's summary can say who promised something, and be wrong; decisions and
            # actions are checked in code (notes.py)
            **({"summary": m["summary"]} if m["others"] or not (m["decisions"] or m["actions"]) else {}),
            "decisions": m["decisions"],
            "actions": [{k: a[k] for k in ("what", "who", "due") if a[k]} for a in m["actions"]], "said": m["said"],
            # else the model hands every action without a name to the user
            **({} if m["others"] else {"note": "One microphone heard everybody: who has to do an action without `who` "
                                               "is not known. Say so instead of guessing."}),
        }
        for m in found
    ]}


@tool("meeting_read", risk=Risk.read, untrusted_output=True)
async def meeting_read(ctx: ToolContext, meeting_id: str, offset: int = 0) -> dict:
    """Read what was said in one recorded meeting. `meeting_id` is the `id` from meeting_search. "You" is the user,
    "Others" is everyone else; without them, one microphone heard everybody and who said a line isn't known. A long one
    comes in parts: when `more` is true, call again with offset = `next_offset`."""
    svc = _service(ctx)
    if svc is None:
        return {"error": "Looking up meetings isn't available right now."}
    meeting = await svc.get(meeting_id)
    if meeting is None or meeting["status"] == "recording":
        return {"error": "There is no such meeting. Use the `id` a meeting_search result gave."}
    if meeting["status"] == "transcribing":  # lines still come and go, so an offset would point somewhere else later
        return {"error": "This meeting is still being written down. Try again in a minute."}
    text = notes.as_text(meeting["lines"], meeting["others"])
    head = {"title": meeting["title"] or "Untitled meeting", "date": meeting["started_at"]}
    return fit_part(head, "text", text, max(0, int(offset or 0)), part_budget(ctx))


class MeetingsPlugin(ToolPlugin):
    id = "meetings"
    display_name = "Your meetings"
    description = "Look up the meetings and calls you recorded: what was said, decided and promised."
    category = "core"
    icon = "IconMicrophone2"
    selection_hint = "questions about the user's meetings and calls: what was said, agreed, decided or promised, and by whom"
    tools = [meeting_search, meeting_read]
