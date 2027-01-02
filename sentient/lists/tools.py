"""Tools for the user's lists (#690). Registered by ``ListsService.start()``. Quick commands call these same tools
without the model. A list never leaves Sentient and nothing on it is ever lost, so nothing here asks first."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BeforeValidator

from sentient.lists.names import split_items
from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool
from sentient.tools.rules import OUTSIDE_KEY

# small models also send "eggs, milk and bread" as one text; the model is only told about the list
Items = Annotated[list[str], BeforeValidator(split_items)]
SHOWN = 100  # things on a list the model reads at once


def _service(ctx: ToolContext) -> Any:
    return getattr(ctx.extra.get("app"), "lists", None)


_UNAVAILABLE = {"error": "Lists are not available right now."}


def _marked(out: dict, *kept: dict) -> dict:
    """``out``, marked as outside content when it repeats a list name or an item that came from there (ADR 0018)."""
    source = next((k["source"] for k in kept if k["source"]), "")
    return {OUTSIDE_KEY: source, **out} if source else out


async def _unknown(svc: Any, name: str) -> dict:
    every = await svc.all()
    have = f"The user's lists: {', '.join(x['name'] for x in every)}." if every else "The user has no lists yet."
    return _marked({"error": f"There is no list called {name}. {have}"}, *every)


@tool("add_to_list", risk=Risk.write, internal=True)
async def add_to_list(ctx: ToolContext, list_name: str, items: Items) -> dict:
    """Put things on one of the user's lists in Sentient, such as shopping, packing or books to read. Use it whenever
    the user says to add or put something on a list. The list is made when there is none with that name.
    `list_name`: "shopping". `items`: one entry for each thing, ["eggs", "2 litres of milk"].
    For a list in another app the user names (Todoist, Trello, Notion), use that app's tools."""
    svc = _service(ctx)
    if svc is None:
        return dict(_UNAVAILABLE)
    from sentient.lists.service import ListError

    try:
        done = await svc.add(list_name, items, source=ctx.untrusted)
    except ListError as exc:
        return {"error": str(exc)}
    return _marked({"status": "success", "list": done["list"]["name"], "added": done["added"],
                    "already_on_it": [i["text"] for i in done["already"]], "left_on_list": done["list"]["open"]},
                   done["list"], *done["already"])


# the user's own list is not outside content (ADR 0018); what a chat with outside content wrote on it is, per result
@tool("read_list", risk=Risk.read, untrusted_output=False)
async def read_list(ctx: ToolContext, list_name: str = "") -> dict:
    """What is on one of the user's lists, such as shopping or packing. Leave `list_name` empty for the names of all
    their lists."""
    svc = _service(ctx)
    if svc is None:
        return dict(_UNAVAILABLE)
    if not list_name.strip():
        every = await svc.all()
        return _marked({"status": "success", "lists": [{"name": x["name"], "left_on_list": x["open"]} for x in every]}, *every)
    found = await svc.find(list_name, loose=True)
    if found is None:
        return await _unknown(svc, list_name)
    left = [i for i in found["items"] if not i["done"]]
    shown = left[:SHOWN]
    return _marked({"status": "success", "list": found["name"], "items": [i["text"] for i in shown], "left_on_list": len(left)},
                   found, *shown)


@tool("take_off_list", risk=Risk.write, internal=True)
async def take_off_list(ctx: ToolContext, list_name: str, items: Items = [],  # noqa: B006 (never changed)
                        everything: bool = False) -> dict:
    """Tick things off one of the user's lists: they got it, did it or no longer want it. `items`: what to take
    off, as on the list. everything=true only when the user wants the whole list cleared."""
    svc = _service(ctx)
    if svc is None:
        return dict(_UNAVAILABLE)
    found = await svc.find(list_name, loose=True)
    if found is None:
        return await _unknown(svc, list_name)
    if not everything and not items:
        return {"error": "Say what to take off the list."}
    done = await svc.take_off(found["id"], items, everything=everything)
    out = {"status": "success", "list": found["name"], "taken_off": [i["text"] for i in done["taken"]],
           "left_on_list": done["list"]["open"]}
    if done["not_found"]:
        out["not_on_it"] = done["not_found"]
    if done["unclear"]:
        out["more_than_one_matches"] = done["unclear"]
    return _marked(out, found, *done["taken"])


class ListsPlugin(ToolPlugin):
    id = "lists"
    display_name = "Lists"
    description = "Your own lists, such as shopping, packing or books to read."
    category = "core"
    icon = "IconChecklist"
    selection_hint = ("shopping list, groceries, packing list, to-do list, wish list, reading list: add something to a list, "
                      "read a list, take something off a list, I bought it")
    tools = [add_to_list, read_list, take_off_list]
