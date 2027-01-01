"""What each night's tidy-up changed, so it can be taken back (#181, docs/API.md section 15, Dreams).

One row in ``dream_changes`` per change: a merge of repeats (``merged``), the same memory in two languages
(``language``), a settled contradiction (``contradiction``) and a short-term memory kept for good (``promoted``). A merge
deletes the memories it folds, so its row keeps a copy of them; the other three only need what a row looked like before.

These copies never outlive what the user asked to forget: :meth:`DreamChanges.forget` runs in every deletion, follows
merges of merges, and removes whole changes. They go after ``dreaming.undo_days`` too, and as soon as a short-term
memory in them would have run out.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from sentient.memory.vectors import pack
from sentient.store.db import now_iso

if TYPE_CHECKING:
    from sentient.memory.facts import FactMemory


def _ids(r: Any) -> set[int]:
    return {int(r["fact_id"]), *(int(i) for i in json.loads(r["others"]))}


def _over(expires_at: str | None) -> bool:
    return bool(expires_at) and str(expires_at) <= now_iso()


class TaskLock:
    """An ``asyncio.Lock`` the task that holds it may take again: removing a source deletes memories, and each deletion
    takes the lock too."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._owner: asyncio.Task | None = None
        self._depth = 0

    def locked(self) -> bool:
        return self._lock.locked()

    async def __aenter__(self) -> None:
        if self._owner is not asyncio.current_task():
            await self._lock.acquire()
            self._owner = asyncio.current_task()
        self._depth += 1

    async def __aexit__(self, *_: object) -> None:
        self._depth -= 1
        if not self._depth:
            self._owner = None
            self._lock.release()


class DreamChanges:
    def __init__(self, mem: FactMemory):
        self.mem = mem
        self.store = mem.store

    # ------------------------------------------------------------------ writing
    async def snapshot(self, ids: list[int]) -> dict[str, Any]:
        """The memories ``ids`` with their sources and the copies merged into them, as they are now."""
        marks = ",".join("?" * len(ids))
        facts = await self.store.fetchall(f"SELECT * FROM facts WHERE id IN ({marks})", ids)
        links = await self.store.fetchall(f"SELECT * FROM fact_sources WHERE fact_id IN ({marks})", ids)
        copies = await self.store.fetchall(
            f"SELECT id, merged_into FROM facts WHERE status = 'merged' AND merged_into IN ({marks})", ids
        )
        return {"facts": [dict(r) for r in facts], "sources": [dict(r) for r in links], "copies": [dict(r) for r in copies]}

    async def begin(self, dream_id: str | None, kind: str, fact_id: int, others: list[int], before: dict) -> int | None:
        """Note a change just before it happens; :meth:`done` makes it part of the diary."""
        if dream_id is None:
            return None
        cur = await self.store.execute(
            "INSERT INTO dream_changes(dream_id, kind, fact_id, others, before, at) VALUES(?,?,?,?,?,?)",
            (dream_id, kind, fact_id, json.dumps(others), json.dumps(before), now_iso()),
        )
        return int(cur.lastrowid)

    async def done(self, change: int | None, **wrote: Any) -> None:
        """``wrote``: what the change itself wrote, so an edit that came right after it is never taken for it."""
        if change is None:
            return
        row = await self.store.fetchone("SELECT kind, fact_id FROM dream_changes WHERE id = ?", (change,))
        if row is None:
            return
        after: dict[str, Any] = wrote
        if row["kind"] == "merged":
            after = await self.snapshot([int(row["fact_id"])])
            for fact in after["facts"]:
                fact.update(wrote)
        await self.store.execute("UPDATE dream_changes SET after = ? WHERE id = ?", (json.dumps(after), change))

    # ------------------------------------------------------------------ forgetting
    async def forget(self, fid: int, content: str | None) -> None:
        """A memory is being deleted: so is every change that holds it, or a memory folded into it. Its words leave the
        other changes too, where they are kept as what a memory said before."""
        rows = await self.store.fetchall("SELECT id, kind, fact_id, others, before, after, undone_at FROM dream_changes")
        if not rows:
            return
        folded = [(int(r["fact_id"]), {int(i) for i in json.loads(r["others"])})
                  for r in rows if r["kind"] == "merged" and not r["undone_at"]]
        # the same memory in another language goes with it (#353)
        folded += [(int(r["merged_into"]), {int(r["id"])}) for r in await self.store.fetchall(
            "SELECT id, merged_into FROM facts WHERE status = 'merged' AND merged_into IS NOT NULL")]
        gone, grew = {fid}, True
        while grew:
            more = set().union(*(others for kept, others in folded if kept in gone)) - gone
            gone |= more
            grew = bool(more)
        for r in rows:
            if gone & {int(r["fact_id"]), *(int(i) for i in json.loads(r["others"]))}:
                await self.store.execute("DELETE FROM dream_changes WHERE id = ?", (r["id"],))
                continue
            for column in ("before", "after"):
                was = json.loads(r[column] or "{}")
                said = [x for x in [was, *was.get("facts", [])] if content and x.get("previous_content") == content]
                for x in said:
                    x["previous_content"] = None
                if said:
                    await self.store.execute(f"UPDATE dream_changes SET {column} = ? WHERE id = ?", (json.dumps(was), r["id"]))

    async def _drop(self, ids: list[int]) -> None:
        """Remove changes, and the earlier ones their merges stand on: those can't be undone any more, and without the
        later one nobody could tell that they hold words of the memory everything ended up in."""
        rows = await self.store.fetchall("SELECT id, kind, fact_id, others, undone_at FROM dream_changes ORDER BY id DESC")
        gone = set(ids)
        for x in rows:  # newest first, so what is dropped here is looked at in its turn
            if x["id"] in gone and x["kind"] == "merged" and not x["undone_at"]:
                folded = {int(i) for i in json.loads(x["others"])}
                gone |= {y["id"] for y in rows if y["id"] < x["id"] and _ids(y) & (_ids(x) if y["kind"] == "merged" else folded)}
        for i in gone:
            await self.store.execute("DELETE FROM dream_changes WHERE id = ?", (i,))

    async def forget_source(self, source: str) -> None:
        """A source is being forgotten: merges that kept a copy of something it said go."""
        async with self.mem.changing:
            held = []
            for r in await self.store.fetchall("SELECT id, before FROM dream_changes WHERE kind = 'merged'"):
                before = json.loads(r["before"])
                if any(x.get("source") == source for x in [*before["facts"], *before["sources"]]):
                    held.append(r["id"])
            await self._drop(held)

    async def prune(self, days: int) -> None:
        now = datetime.now(UTC)
        old = await self.store.fetchall(
            "SELECT id FROM dream_changes WHERE at < ? OR (after IS NULL AND at < ?)",  # the second: a crash halfway
            ((now - timedelta(days=days)).isoformat(), (now - timedelta(hours=1)).isoformat()),
        )
        ran_out = [r["id"] for r in await self.store.fetchall("SELECT id, before FROM dream_changes WHERE kind = 'merged'")
                   if any(_over(f["expires_at"]) for f in json.loads(r["before"])["facts"])]
        await self._drop([*(r["id"] for r in old), *ran_out])

    # ------------------------------------------------------------------ reading
    async def of(self, dream_ids: list[str]) -> dict[str, list[dict]]:
        """``{dream id: [DreamChange]}`` in the order they happened."""
        out: dict[str, list[dict]] = {d: [] for d in dream_ids}
        if not dream_ids:
            return out
        rows = await self.store.fetchall(
            f"SELECT * FROM dream_changes WHERE after IS NOT NULL AND dream_id IN ({','.join('?' * len(dream_ids))})"
            " ORDER BY id", dream_ids,
        )
        live = await self._live()
        for r in rows:
            others = [int(i) for i in json.loads(r["others"])]
            now = await self._now([int(r["fact_id"]), *others])
            before = {int(f["id"]): f["content"] for f in json.loads(r["before"]).get("facts", [])}
            after = {int(f["id"]): f["content"] for f in json.loads(r["after"]).get("facts", [])}
            kept = after.get(int(r["fact_id"])) or (now.get(int(r["fact_id"])) or {}).get("content")
            if kept is None:
                continue
            texts = [before.get(i) or (now.get(i) or {}).get("content") for i in others]
            if r["kind"] == "merged":  # a merge can keep the words of one it folded: only the others are news
                texts = [t for t in (before.get(int(r["fact_id"])), *texts) if t != kept] or texts
            reason = None if r["undone_at"] else self._blocked(r, now, live)
            out[r["dream_id"]].append({
                "id": int(r["id"]), "kind": r["kind"], "fact_id": int(r["fact_id"]), "text": kept,
                "others": [t for t in texts if t], "undone_at": r["undone_at"],
                "can_undo": r["undone_at"] is None and reason is None, "reason": reason,
            })
        return out

    async def _now(self, ids: list[int]) -> dict[int, dict]:
        rows = await self.store.fetchall(f"SELECT * FROM facts WHERE id IN ({','.join('?' * len(ids))})", ids)
        return {int(r["id"]): dict(r) for r in rows}

    async def _live(self) -> list[Any]:
        """The changes still in place: of those that build on each other, only the last one can be taken back."""
        return await self.store.fetchall(
            "SELECT id, kind, fact_id, others FROM dream_changes WHERE undone_at IS NULL AND after IS NOT NULL"
        )

    @staticmethod
    def _blocked(r: Any, now: dict[int, dict], live: list[Any]) -> str | None:
        """Why this change can't be taken back: ``changed`` (the memory was edited, merged or deleted since) or
        ``expired`` (a short-term memory in it would have run out by now)."""
        kept = now.get(int(r["fact_id"]))
        others = [int(i) for i in json.loads(r["others"])]
        before = json.loads(r["before"])
        if r["kind"] == "language":  # the kept one was never changed, so only the copy matters
            copy = now.get(others[0])
            if copy is None or copy["status"] != "merged" or copy["merged_into"] != r["fact_id"]:
                return "changed"
            if any(x["id"] > r["id"] and x["kind"] == "language" and x["others"] == r["others"] for x in live):  # brought back since, and merged again
                return "changed"
            return "expired" if _over(copy["expires_at"]) else None
        if kept is None or kept["status"] != "active" or kept["state"] != "current":
            return "changed"
        # by order, not by date: two in the same clock tick share one
        if r["kind"] in {"merged", "contradiction"} and any(
                x["id"] > r["id"] and x["kind"] == r["kind"] and x["fact_id"] == r["fact_id"] for x in live):
            return "changed"
        if r["kind"] == "merged":
            after = json.loads(r["after"])["facts"][0]
            # the date, not only the words: an edit, or a later merge, can leave those as they are
            if (kept["content"], kept["updated_at"]) != (after["content"], after["updated_at"]) or any(i in now for i in others):
                return "changed"
            return "expired" if any(_over(f["expires_at"]) for f in before["facts"]) else None
        if r["kind"] == "contradiction":
            old = now.get(others[0])
            if old is None or old["state"] != "superseded" or old["superseded_by"] != kept["id"]:
                return "changed"
            return "expired" if _over(old["expires_at"]) else None
        if kept["memory_type"] != "long-term" or kept["updated_at"] != json.loads(r["after"])["updated_at"]:
            return "changed"
        return "expired" if _over(before["expires_at"]) else None

    # ------------------------------------------------------------------ undoing
    async def undo(self, change: int) -> str | None:
        """Take one change back. None when done, else why not (:meth:`_blocked`)."""
        async with self.mem.changing:  # nothing is deleted between looking and putting copies back
            return await self._undo(change)

    async def _undo(self, change: int) -> str | None:
        r = await self.store.fetchone("SELECT * FROM dream_changes WHERE id = ? AND after IS NOT NULL", (change,))
        if r is None or r["undone_at"]:
            return "changed"
        fid, others = int(r["fact_id"]), [int(i) for i in json.loads(r["others"])]
        now = await self._now([fid, *others])
        reason = self._blocked(r, now, await self._live())
        if reason is not None:
            return reason
        before = json.loads(r["before"])
        undone = ("UPDATE dream_changes SET undone_at = ? WHERE id = ?", [now_iso(), change])
        if r["kind"] == "merged":
            ok = await self._unfold(fid, before, json.loads(r["after"]), now[fid], undone)
        elif r["kind"] == "language":
            ok = await self.mem.unmerge(others[0], undone) is not None
        elif r["kind"] == "contradiction":
            ok = await self._unsettle(now[fid], now[others[0]], before, json.loads(r["after"]), undone)
        else:  # promoted: it has to come up again before it's kept
            ok = await self._write([(
                "UPDATE facts SET memory_type = 'short-term', expires_at = ?, recall_count = 0, recall_keys = '[]',"
                " updated_at = ? WHERE id = ? AND updated_at = ?",
                [before["expires_at"], before["updated_at"], fid, now[fid]["updated_at"]],
            ), undone], {})
            if ok:
                self.mem.publish("UPDATE", fid, now[fid]["content"], reason="undone")
        return None if ok else "changed"

    async def _write(self, statements: list[tuple[str, list]], texts: dict[int, str]) -> bool:
        """Run ``statements`` and put the vectors of ``texts`` back, in one commit. The first one names the memory as it
        was looked at: when it was edited since (embedding takes a while), nothing is written and this is False."""
        vecs = await self.mem._embed(list(texts.values())) if texts else []  # also makes sure the vector table exists
        db, table = self.store.db, self.mem.vec.name
        try:
            cur = await db.execute(*statements[0])
            if not cur.rowcount:
                await db.rollback()
                return False
            for sql, params in statements[1:]:
                await db.execute(sql, params)
            for fid, vec in zip(texts, vecs, strict=True):
                await db.execute(f"DELETE FROM {table} WHERE rowid = ?", (fid,))
                await db.execute(f"INSERT INTO {table}(rowid, embedding) VALUES(?, ?)", (fid, pack(vec)))
            await db.commit()
            return True
        except BaseException:
            await db.rollback()
            raise

    async def _unfold(self, fid: int, before: dict, after: dict, now: dict, undone: tuple[str, list]) -> bool:
        was = next(f for f in before["facts"] if int(f["id"]) == fid)
        back = [f for f in before["facts"] if int(f["id"]) != fid]
        restored = ["content", "topics", "memory_type", "expires_at", "act_until", "previous_content", "updated_at"]
        if now["recall_count"] >= was["recall_count"]:  # fewer: it was promoted and that was undone, so it counts from zero
            restored += ["recall_count", "recall_keys"]
        if now["confidence"] == after["facts"][0]["confidence"]:  # unless the user confirmed it since
            restored.append("confidence")
        todo: list[tuple[str, list]] = [(
            f"UPDATE facts SET {', '.join(f'{c} = ?' for c in restored)} WHERE id = ? AND updated_at = ?",
            [*(was.get(c) for c in restored), fid, now["updated_at"]],
        )]
        own = {s["source"] for s in before["sources"] if int(s["fact_id"]) == fid}
        # not one the memory was learned from again since: that link is its own now (``link_sources``)
        todo += [("DELETE FROM fact_sources WHERE fact_id = ? AND source = ? AND merged_from IS NOT NULL", [fid, s["source"]])
                 for s in after["sources"] if s["source"] not in own]
        for table, rows in (("facts", back), ("fact_sources", [s for s in before["sources"] if int(s["fact_id"]) != fid])):
            todo += [(f"INSERT INTO {table}({', '.join(x)}) VALUES({', '.join('?' * len(x))})", list(x.values()))
                     for x in rows]
        todo += [("UPDATE facts SET merged_into = ? WHERE id = ? AND status = 'merged' AND merged_into = ?",
                  [c["merged_into"], c["id"], fid]) for c in before["copies"]]
        ids = [fid, *(int(f["id"]) for f in back)]
        todo += [await self.mem.apart_sql([(a, b) for n, a in enumerate(ids) for b in ids[n + 1:]]), undone]
        if not await self._write(todo, {fid: was["content"], **{int(f["id"]): f["content"] for f in back}}):
            return False
        self.mem.publish("UPDATE", fid, was["content"], reason="undone")
        for f in back:
            self.mem.publish("ADD", int(f["id"]), f["content"], reason="undone")
        return True

    async def _unsettle(self, kept: dict, old: dict, before: dict, after: dict, undone: tuple[str, list]) -> bool:
        todo: list[tuple[str, list]] = [(
            "UPDATE facts SET state = 'current', superseded_by = NULL, updated_at = ?"
            " WHERE id = ? AND updated_at = ? AND superseded_by = ?",
            [before["updated_at"], old["id"], old["updated_at"], kept["id"]],
        ), (
            "UPDATE facts SET previous_content = ? WHERE id = ? AND previous_content = ?",
            [before["previous_content"], kept["id"], old["content"]],
        ), (  # untouched since: as it was before, so a change from before this one can be taken back too
            "UPDATE facts SET updated_at = ? WHERE id = ? AND updated_at = ?",
            [before["kept_at"], kept["id"], after["updated_at"]],
        ), await self.mem.apart_sql([(int(kept["id"]), int(old["id"]))]), undone]
        if not await self._write(todo, {int(old["id"]): old["content"]}):
            return False
        self.mem.publish("ADD", int(old["id"]), old["content"], reason="undone")
        return True
