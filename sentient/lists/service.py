"""Lists the user keeps (#690): shopping, packing, books to read. Kept in SQLite, changed by quick commands
(``sentient.agent.fastpath``, no model), by the model through the ``lists`` tools, and over REST (the Lists page).

A list is made the first time something is put on it. Taking something off ticks it, so nothing is lost by a wrong
word; deleting is for the Lists page only, and Undo brings a list or an item back for ``KEEP_DAYS``.

What the model wrote in a run that had read outside content, an item or the name of a new list, keeps where that came
from (``source``), and every tool that returns it says so (ADR 0018): a web page can't put instructions on a list for another chat to find.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any

from sentient.lists.names import (
    COMMON,
    MAX_TEXT,
    clean,
    item_key,
    name_key,
    same_words,
    shown_name,
    split_items,
)
from sentient.services import Service
from sentient.store.db import new_id, now_iso

log = logging.getLogger(__name__)

MAX_LISTS, MAX_ITEMS = 100, 500   # lists, and things on one list that aren't ticked
KEEP_DAYS = 30


class ListError(ValueError):
    """Something a list can't do, in a plain sentence."""


class ListsService(Service):
    name = "lists"

    def __init__(self, app):
        super().__init__(app)
        self._lock = asyncio.Lock()  # two "add" calls of one round must not both make the list

    async def start(self) -> None:
        from sentient.lists.tools import ListsPlugin

        if not any(p.id == ListsPlugin.id for p in self.app.registry.plugins()):
            self.app.registry.register(ListsPlugin())
        before = (datetime.now(UTC) - timedelta(days=KEEP_DAYS)).isoformat()
        await self.app.store.execute(
            "DELETE FROM list_items WHERE deleted_at < ? OR list_id IN (SELECT id FROM lists WHERE deleted_at < ?)",
            (before, before))
        await self.app.store.execute("DELETE FROM lists WHERE deleted_at < ?", (before,))

    # ------------------------------------------------------------------ reading
    async def all(self) -> list[dict]:
        """Every list, the one changed last first, with how much is open and ticked on it."""
        rows = await self.app.store.fetchall(
            "SELECT l.*, COUNT(i.id) - COUNT(i.done_at) AS open, COUNT(i.done_at) AS done FROM lists l"
            " LEFT JOIN list_items i ON i.list_id = l.id AND i.deleted_at IS NULL"
            " WHERE l.deleted_at IS NULL GROUP BY l.id ORDER BY l.updated_at DESC, l.rowid DESC")
        return [{"id": r["id"], "name": r["name"], "open": r["open"], "done": r["done"], "source": r["source"],
                 "created_at": r["created_at"], "updated_at": r["updated_at"]} for r in rows]

    async def get(self, list_id: str) -> dict | None:
        found = next((x for x in await self.all() if x["id"] == list_id), None)
        if found is None:
            return None
        rows = await self.app.store.fetchall(
            "SELECT * FROM list_items WHERE list_id = ? AND deleted_at IS NULL ORDER BY rowid", (list_id,))
        return {**found, "items": [
            {"id": r["id"], "text": r["text"], "done": r["done_at"] is not None, "done_at": r["done_at"],
             "created_at": r["created_at"], "source": r["source"]} for r in rows]}

    async def find(self, name: str, *, loose: bool = False) -> dict | None:
        """The list the user means by ``name``, with its items. ``loose``: also the only one with these words in its
        name, "packing" for "Goa packing". Not for adding: eggs for "shopping" don't belong on "Christmas shopping"."""
        key, words = name_key(name), same_words(name)
        rows = await self.app.store.fetchall("SELECT id, name_key FROM lists WHERE deleted_at IS NULL")
        row = next((r for r in rows if r["name_key"] == key), None) or next(
            (r for r in rows if words and same_words(r["name_key"]) == words), None)  # "book list" for "Books"
        if row is None and loose and words:
            part = [r for r in rows if words <= same_words(r["name_key"])]
            row = part[0] if len(part) == 1 else None
        return await self.get(row["id"]) if row else None

    async def holding(self, items: Any) -> dict | None:
        """The one list with every one of ``items`` still on it, for "I got the eggs"; None when none or several have."""
        keys = {item_key(i) for i in split_items(items)}
        every = [await self.get(x["id"]) for x in await self.all()]
        with_all = [x for x in every if x and keys and keys <= {item_key(i["text"]) for i in x["items"] if not i["done"]}]
        return with_all[0] if len(with_all) == 1 else None

    # ------------------------------------------------------------------ changing
    async def create(self, name: str) -> dict:
        async with self._lock:
            return await self._create(name)

    async def _create(self, name: str, *, source: str = "") -> dict:
        shown, key = shown_name(name), name_key(name)
        if not key:
            raise ListError("Give the list a name.")
        if (same := await self.find(name)) is not None:
            raise ListError(f"You already have a list called {same['name']}.")
        if len(await self.all()) >= MAX_LISTS:
            raise ListError(f"That would be more than {MAX_LISTS} lists. Delete one first.")
        list_id, now = new_id(), now_iso()
        await self.app.store.execute(
            "INSERT INTO lists(id, name, name_key, source, created_at, updated_at) VALUES(?,?,?,?,?,?)",
            (list_id, shown, key, "" if key in COMMON else source[:80], now, now))  # "Shopping" says nothing
        return await self._changed(list_id)

    async def rename(self, list_id: str, name: str) -> dict | None:
        async with self._lock:
            if await self.get(list_id) is None:
                return None
            shown, key = shown_name(name), name_key(name)
            if not key:
                raise ListError("Give the list a name.")
            same = await self.find(name)
            if same is not None and same["id"] != list_id:
                raise ListError(f"You already have a list called {same['name']}.")
            # the user's own words now
            await self.app.store.execute(
                "UPDATE lists SET name = ?, name_key = ?, source = '' WHERE id = ?", (shown, key, list_id))
            return await self._changed(list_id)

    async def delete(self, list_id: str) -> bool:
        async with self._lock:
            if await self.get(list_id) is None:
                return False
            await self.app.store.execute("UPDATE lists SET deleted_at = ? WHERE id = ?", (now_iso(), list_id))
        self.app.bus.publish("lists.updated", {"list_id": list_id, "deleted": True})
        return True

    async def restore(self, list_id: str) -> dict | None:
        async with self._lock:
            row = await self.app.store.fetchone("SELECT * FROM lists WHERE id = ?", (list_id,))
            if row is None:
                return None
            if row["deleted_at"] is not None:
                if await self.find(row["name"]) is not None:
                    raise ListError(f"You have a new list called {row['name']}. Rename it first.")
                if len(await self.all()) >= MAX_LISTS:
                    raise ListError(f"That would be more than {MAX_LISTS} lists. Delete one first.")
                await self.app.store.execute("UPDATE lists SET deleted_at = NULL WHERE id = ?", (list_id,))
            return await self._changed(list_id)

    async def add(self, name: str, items: Any, *, source: str = "") -> dict:
        """Put ``items`` on the list called ``name``, which is made when there is none. ``{list, added, already}``:
        ``already`` holds the items that were on it, as they are there."""
        wanted = split_items(items)
        if not wanted:
            raise ListError("Say what to put on the list.")
        async with self._lock:
            found = await self.find(name)
            return await self._add_to((found or await self._create(name, source=source))["id"], wanted, source=source)

    async def add_to(self, list_id: str, items: Any, *, source: str = "") -> dict:
        async with self._lock:
            return await self._add_to(list_id, items, source=source)

    async def _add_to(self, list_id: str, items: Any, *, source: str) -> dict:
        found = await self.get(list_id)
        if found is None:
            raise ListError("That list is gone.")
        still = {item_key(i["text"]): i for i in found["items"] if not i["done"]}
        wanted = split_items(items)
        already, added = [still[k] for t in wanted if (k := item_key(t)) in still], [t for t in wanted if item_key(t) not in still]
        self._room(found["open"] + len(added))
        for text in added:
            for old in found["items"]:  # ticked last week, wanted again
                if old["done"] and item_key(old["text"]) == item_key(text):
                    await self.app.store.execute("DELETE FROM list_items WHERE id = ?", (old["id"],))
            await self.app.store.execute(
                "INSERT INTO list_items(id, list_id, text, source, created_at) VALUES(?,?,?,?,?)",
                (new_id(), list_id, text, source[:80], now_iso()))
        return {"list": await self._changed(list_id) if added else found, "added": added, "already": already}

    async def take_off(self, list_id: str, items: Any = (), *, everything: bool = False) -> dict:
        """Tick ``items`` (or everything) off. ``{list, taken, not_found, unclear}``: ``taken`` holds the items,
        ``unclear`` what matches more than one thing, which is left alone."""
        async with self._lock:
            return await self._take_off(list_id, items, everything)

    async def _take_off(self, list_id: str, items: Any, everything: bool) -> dict:
        found = await self.get(list_id)
        if found is None:
            raise ListError("That list is gone.")
        still = [i for i in found["items"] if not i["done"]]
        taken, missing, unclear = (still, [], []) if everything else ([], [], [])
        for text in [] if everything else split_items(items):
            key = item_key(text)
            same = [i for i in still if item_key(i["text"]) == key]  # two after one was changed in the window: both
            hits = same or [i for i in still if re.search(rf"\b{re.escape(key)}\b", item_key(i["text"]))]  # "eggs" for "12 eggs"
            if same or len(hits) == 1:
                taken += [h for h in hits if h not in taken]
            else:
                (unclear if hits else missing).append(text)
        await self._set([i["id"] for i in taken], "done_at", now_iso())
        return {"list": await self._changed(list_id) if taken else found, "taken": taken,
                "not_found": missing, "unclear": unclear}

    async def change_item(self, list_id: str, item_id: str, *, text: str | None = None, done: bool | None = None) -> dict | None:
        async with self._lock:
            found = await self.get(list_id)
            item = next((i for i in (found or {}).get("items", []) if i["id"] == item_id), None)
            if found is None or item is None:
                return None
            if text is not None and not item_key(text):
                raise ListError("Say what it is.")
            if done is False and item["done"]:
                self._room(found["open"] + 1)
            if text is not None:  # the user's own words now, whoever wrote it first
                await self.app.store.execute(
                    "UPDATE list_items SET text = ?, source = '' WHERE id = ?", (clean(text, MAX_TEXT), item_id))
            if done is not None:
                await self._set([item_id], "done_at", now_iso() if done else None)
            return await self._changed(list_id)

    async def delete_items(self, list_id: str, ids: Iterable[str] = (), *, done: bool = False) -> dict | None:
        """Delete the items in ``ids``, or with ``done`` every ticked one. ``{list, deleted: [ids]}``."""
        async with self._lock:
            found = await self.get(list_id)
            if found is None:
                return None
            wanted = set(ids)
            gone = [i["id"] for i in found["items"] if (i["done"] if done else i["id"] in wanted)]
            await self._set(gone, "deleted_at", now_iso())
            return {"list": await self._changed(list_id) if gone else found, "deleted": gone}

    async def restore_items(self, list_id: str, ids: Iterable[str]) -> dict | None:
        """Bring deleted items back. One that is on the list again meanwhile stays deleted, so there is one of it."""
        async with self._lock:
            found = await self.get(list_id)
            if found is None:
                return None
            rows = await self.app.store.fetchall(
                "SELECT * FROM list_items WHERE list_id = ? AND deleted_at IS NOT NULL ORDER BY rowid", (list_id,))
            wanted, still, back = set(ids), {item_key(i["text"]) for i in found["items"] if not i["done"]}, []
            for r in rows:
                if r["id"] not in wanted or (r["done_at"] is None and item_key(r["text"]) in still):
                    continue
                if r["done_at"] is None:
                    still.add(item_key(r["text"]))
                    found["open"] += 1
                back.append(r["id"])
            self._room(found["open"])
            await self._set(back, "deleted_at", None)
            return await self._changed(list_id)

    # ------------------------------------------------------------------ inside
    @staticmethod
    def _room(open_items: int) -> None:
        if open_items > MAX_ITEMS:
            raise ListError(f"A list holds {MAX_ITEMS} things.")

    async def _set(self, ids: list[str], column: str, value: str | None) -> None:
        for item_id in ids:
            await self.app.store.execute(f"UPDATE list_items SET {column} = ? WHERE id = ?", (value, item_id))

    async def _changed(self, list_id: str) -> dict:
        await self.app.store.execute("UPDATE lists SET updated_at = ? WHERE id = ?", (now_iso(), list_id))
        self.app.bus.publish("lists.updated", {"list_id": list_id, "deleted": False})
        found = await self.get(list_id)
        assert found is not None
        return found
