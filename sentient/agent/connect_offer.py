"""Offer to connect the app a message needs (#668).

The tools of an app that isn't connected are left out of what the model sees, so asked "What's on my calendar
tomorrow?" it used to answer that it has no access and to look it up yourself. Which app a message needs is decided
here in code, from words that are about the user's own calendar, email or home, or that send something to an app by
name. Then the model gets one short note (``prompt_note``), and after its reply the chat shows a card with a Connect
button (``OFFER_EVENT``, an event row: never sent to a model). The model names no app and writes no link.

It stays out of the way: a question about a thing in general ("What is a calendar?") offers nothing, each app gets one
card per chat, and none any more after "Don't offer this again". The model still gets the note then, so it doesn't say
that something is impossible."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from sentient.agent.toolselect import named_plugins
from sentient.tools.rules import EVENT_ROLE

OFFER_EVENT = "connect_offer"
NEVER_META = "connect_offer.never"  # JSON list of app ids the user never wants offered
MAX_TEXT = 2000
# how long a message still reads as a request to Sentient; a pasted article that mentions a calendar is none
MAX_WORDS = 80

_WHEN = (r"(?:today|tonight|tomorrow|this (?:morning|afternoon|evening|week|weekend|month)|next (?:week|month)|"
         r"(?:on |this |next )?(?:mon|tues|wednes|thurs|fri|satur|sun)day)")
_MEETING = r"(?:meetings?|appointments?|calls?|interviews?)"
_MAIL = r"e-?mails?"
_HOME = r"(?:lights?|lamps?|bulbs?|fan|heater|heating|air con(?:ditioner|ditioning)?|ac|thermostat|plugs?|switch|blinds?|curtains?)"
# what a message needs -> (the apps that give it, words that say so, words of a server that gives it too)
NEEDS: dict[str, tuple[tuple[str, ...], re.Pattern[str], re.Pattern[str]]] = {
    "calendar": (("gcalendar",), re.compile(
        rf"\b(?:my|our) (?:\w+ )?(?:calendar|schedule|agenda)\b|\b(?:on|in|to|from) the calendar\b"
        rf"|\b(?:do|did|have|am|are|when|what|which|any)\b[^.?!\n]{{0,40}}\b{_MEETING}\b[^.?!\n]{{0,25}}\b{_WHEN}"
        rf"|\bam i (?:free|busy|available)\b|\bwhen am i (?:free|busy)\b|\bwhat(?:'s| is| do i have) (?:on |planned )?(?:for )?{_WHEN}\s*\?"
        rf"|\b(?:schedule|set up|reschedule|move|cancel|postpone) (?:a |an |the |my )?(?:\w+ ){{0,3}}{_MEETING}\b"
        r"|\b(?:mi calendario|mein(?:em|en)? kalender|mon (?:agenda|calendrier))\b|कैलेंडर", re.I),
        re.compile(r"calendar", re.I)),
    "email": (("gmail", "email_imap"), re.compile(
        rf"\b(?:my|our) (?:\w+ )?(?:{_MAIL}|inbox|mailbox)\b|\bin the inbox\b|\b(?:e-?mailed|mailed) (?:me|us)\b|\b{_MAIL} me\b"
        rf"|\b(?:any|new|unread|latest|last) (?:\w+ )?{_MAIL}\b|\b{_MAIL} (?:from|about)\b"
        rf"|\b(?:send|reply to|answer|forward|find|search|read|check)\b[^.?!\n]{{0,40}}\b{_MAIL}\b(?! address)"
        r"|(?:^|\b(?:please|can you|could you|and|then) )e-?mail (?!is\b|address|marketing|template)\w+"
        r"|\b(?:mis? correos?|meine (?:e-?)?mails?|mes (?:e-?)?mails?|mon courrier)\b|ईमेल", re.I),
        re.compile(r"e-?mail", re.I)),
    "home": (("home_assistant",), re.compile(
        rf"\b(?:turn|switch) (?:on|off) (?:\w+ ){{0,4}}{_HOME}\b|\b(?:turn|switch) (?:\w+ ){{0,4}}{_HOME} (?:on|off)\b"
        rf"|\bdim (?:\w+ ){{0,3}}lights?\b|\b(?:set|turn up|turn down|raise|lower) (?:the |my )(?:\w+ )?(?:thermostat|heating|heater|ac)\b",
        re.I), re.compile(r"home assistant|smart home|\blights?\b", re.I)),
}
# a question about the thing itself, or how the user does it by hand: nothing of theirs is needed for the answer
_GENERAL = re.compile(
    r"^\W*(?:what(?:'s| is| are) (?!(?:an? |the )?(?:on|in|my|next|new)\b)(?:(?!\b(?:my|our)\b)[\w ]){1,40}\?*\s*$|explain\b|define\b"
    r"|how (?:do|can|should|would) (?:i|you|one|we)\b|how to\b|what does\b|which is better\b|tell me about\b(?! my))", re.I)
_DO = (r"(?:add|append|assign|check|close|comment|copy|create|delete|find|get|list|look|make|message|move|open|pin|post|put|"
       r"read|remove|save|search|send|share|show|summari[sz]e|sync|tell|update|upload|what|which|who|write)")


def _named(text: str, catalog: list[dict]) -> list[str]:
    """Apps the message wants something done in: "add milk to my Trello board", not "What is Trello?"."""
    if not re.search(rf"\b{_DO}\b", text, re.I):
        return []
    ids = named_plugins(text, catalog)
    found = []
    for p in catalog:
        name = re.escape(p["display_name"])
        if p["id"] in ids and re.search(rf"\b(?:my|our|in|on|to|from|into|onto|using|with|via)\b (?:\w+ ){{0,2}}{name}\b", text, re.I):
            found.append(p["id"])
    return found


def needed(text: str, catalog: list[dict], connected: set[str]) -> list[str]:
    """Ids of the apps that could do what ``text`` asks and aren't connected. ``catalog`` is the registry's, with hidden
    apps: one whose tools are all ruled out (Never) has none and is never offered."""
    text = text[:MAX_TEXT].strip()
    if not text or len(text.split()) > MAX_WORDS or _GENERAL.match(text):
        return []
    usable = {p["id"]: p for p in catalog if p["tools"] and p.get("category", "core") != "core"}
    servers = [f"{p['display_name']} {p['description']} " + " ".join(t["name"].replace("_", " ") for t in p["tools"])
               for p in usable.values() if p["id"].startswith("mcp_") and p["id"] in connected]
    out: list[str] = []
    offered = [p for p in usable.values() if p["id"] not in connected and not p["id"].startswith("mcp_")]
    named = _named(text, offered)
    for apps, asks, server in NEEDS.values():
        # "in Gmail": only that one, not every app that does email. What else the message needs is still offered
        if any(a in apps or server.search(f"{usable[a]['display_name']} {usable[a]['description']}") for a in named):
            continue
        if asks.search(text) and not connected & set(apps) and not any(server.search(s) for s in servers):
            out += [a for a in apps if a in usable]
    return list(dict.fromkeys([*named, *out]))


def need_of(app_id: str) -> str:
    """What an app is offered for. Two with the same need stand in for each other (Gmail and IMAP)."""
    return next((need for need, (apps, _, _) in NEEDS.items() if app_id in apps), app_id)


def prompt_note(names: list[list[str]], *, card: bool) -> str:
    """What the model is told. In chat apps and by voice there is no card to press. The ready sentence is for small
    models: told only the rules, qwen3:8b made up a link of its own, or asked whether it should connect the app.
    ``names``: one list for each thing the message needs, holding the apps that would each do."""
    apps = " and ".join(" or ".join(n) for n in names)
    isnt, it = ("isn't", "it") if len(names) == 1 else ("aren't", "them")
    how = (f"You can connect {it} with the button{'s' if it == 'them' else ''} below." if card
           else f"You can connect {it} in Sentient on your computer, under Integrations.")
    return (
        "## An app that isn't connected yet\n"
        f"The user's message needs {apps}, which Sentient works with but the user hasn't connected. Reply in one or two short "
        f"sentences like this, in the user's language: \"{apps} {isnt} connected yet, so I can't do that for now. {how}\" "
        + ("Sentient adds the button itself: write no link. " if card else "")
        + "You can't connect it yourself, so don't offer to. Don't send the user to another app or website to look it up, and "
        "never make up what is in it. If a part of the message can be done without it, do that part."
    )


class ConnectOffers:
    def __init__(self, app: Any) -> None:
        self.app = app
        self._saving = asyncio.Lock()  # the window turns down two apps at once (Gmail and IMAP)

    async def never(self) -> list[str]:
        try:
            ids = json.loads(await self.app.store.get_meta(NEVER_META) or "[]")
        except ValueError:
            ids = []
        return [str(i) for i in ids] if isinstance(ids, list) else []

    async def forget(self, app_id: str) -> None:
        """The user never wants this app offered again. KeyError when there is no such app."""
        if self.app.integrations.plugin(app_id) is None:
            raise KeyError(app_id)
        async with self._saving:
            await self.app.store.set_meta(NEVER_META, json.dumps(sorted({*await self.never(), app_id})))

    async def find(self, text: str) -> list[str]:
        """Apps this message needs that aren't connected."""
        integrations = getattr(self.app, "integrations", None)
        if integrations is None:
            return []
        return needed(text, self.app.registry.catalog(include_hidden=True), await integrations.connected_plugins())

    async def fresh(self, ids: list[str], session_id: str) -> list[str]:
        """Those of ``ids`` that get a card: not offered in this chat before, and not turned down for good."""
        if not ids:
            return []
        rows = await self.app.store.fetchall(
            "SELECT content FROM messages WHERE session_id = ? AND role = ? AND name = ?", (session_id, EVENT_ROLE, OFFER_EVENT))
        before = {a for r in rows for a in json.loads(r["content"] or "{}").get("apps", [])} | set(await self.never())
        return [i for i in ids if i not in before]

    def names(self, ids: list[str]) -> list[list[str]]:
        """Their names, those that stand in for each other together."""
        out: dict[str, list[str]] = {}
        for i in ids:
            if (p := self.app.integrations.plugin(i)) is not None:
                out.setdefault(need_of(i), []).append(p.display_name)
        return list(out.values())

    async def note(self, session_id: str, ids: list[str]) -> None:
        await self.app.store.add_message(
            session_id, EVENT_ROLE, json.dumps({"event": OFFER_EVENT, "apps": ids}), name=OFFER_EVENT)

    async def current(self, session_id: str) -> list[dict]:
        """The offer under the chat's last reply, ``[]`` once the user has written something else. An app that got
        connected stays in it with ``connected``, so the window can offer to ask again."""
        row = await self.app.store.fetchone(
            "SELECT role, name, content FROM messages WHERE session_id = ? AND (role = 'user' OR name = ?)"
            " ORDER BY created_at DESC, rowid DESC LIMIT 1", (session_id, OFFER_EVENT))
        if row is None or row["role"] != EVENT_ROLE:
            return []
        never, out = set(await self.never()), []
        for i in json.loads(row["content"] or "{}").get("apps", []):
            p = self.app.integrations.plugin(i)
            if p is not None and i not in never:
                out.append({"id": i, "display_name": p.display_name, "icon": p.icon, "need": need_of(i),
                            "connected": await self.app.integrations.is_connected(i)})
        return out
