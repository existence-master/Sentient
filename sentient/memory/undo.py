"""What each night's tidy-up changed, so it can be taken back (#181, docs/API.md section 15, Dreams).

One row in ``dream_changes`` per change: a merge of repeats (``merged``), the same memory in two languages
(``language``), a settled contradiction (``contradiction``) and a short-term memory kept for good (``promoted``). A merge
deletes the memories it folds, so its row keeps a copy of them; the other three only need what a row looked like before.

These copies never outlive what the user asked to forget: :meth:`DreamChanges.forget` runs in every deletion, follows
merges of merges, and removes whole changes. They go after ``dreaming.undo_days`` too, and as soon as a short-term
memory in them would have run out.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from sentient.memory.vectors import pack
from sentient.store.db import now_iso

if TYPE_CHECKING:
    from sentient.memory.facts import FactMemory


def _over(expires_at: str | None) -> bool:
    return bool(expires_at) and str(expires_at) <= now_iso()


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

    async def done(self, change: int | None) -> None:
        if change is None:
            return
        row = await self.store.fetchone("SELECT kind, fact_id FROM dream_changes WHERE id = ?", (change,))
        if row is None:
            return
        after = await self.snapshot([int(row["fact_id"])]) if row["kind"] == "merged" else {}
        await self.store.execute("UPDATE dream_changes SET after = ? WHERE id = ?", (json.dumps(after), change))

    # ------------------------------------------------------------------ forgetting
    async def forget(self, fid: int, content: str | None) -> None:
        """A memory is being deleted: so is every change that holds it, or a memory folded into it. Its words leave the
        other changes too, where they are kept as what a memory said before."""
        rows = await self.store.fetchall("SELECT id, kind, fact_id, others, before FROM dream_changes")
        if not rows:
            return
        folded = [(int(r["fact_id"]), {int(i) for i in json.loads(r["others"])}) for r in rows if r["kind"] == "merged"]
        gone, grew = {fid}, True
        while grew:
            more = set().union(*(others for kept, others in folded if kept in gone)) - gone
            gone |= more
            grew = bool(more)
        for r in rows:
            if gone & {int(r["fact_id"]), *(int(i) for i in json.loads(r["others"]))}:
                await self.store.execute("DELETE FROM dream_changes WHERE id = ?", (r["id"],))
                continue
            before = json.loads(r["before"])
            said = [x for x in [before, *before.get("facts", [])] if content and x.get("previous_content") == content]
            for x in said:
                x["previous_content"] = None
            if said:
                await self.store.execute("UPDATE dream_changes SET before = ? WHERE id = ?", (json.dumps(before), r["id"]))

    async def forget_source(self, source: str) -> None:
        """A source is being forgotten: merges that kept a copy of something it said go."""
        for r in await self.store.fetchall("SELECT id, before FROM dream_changes WHERE kind = 'merged'"):
            before = json.loads(r["before"])
            if any(x.get("source") == source for x in [*before["facts"], *before["sources"]]):
                await self.store.execute("DELETE FROM dream_changes WHERE id = ?", (r["id"],))

    async def prune(self, days: int) -> None:
        now = datetime.now(UTC)
        await self.store.execute(
            "DELETE FROM dream_changes WHERE at < ? OR (after IS NULL AND at < ?)",  # the second: a crash halfway
            ((now - timedelta(days=days)).isoformat(), (now - timedelta(hours=1)).isoformat()),
        )
        for r in await self.store.fetchall("SELECT id, before FROM dream_changes WHERE kind = 'merged'"):
            if any(_over(f["expires_at"]) for f in json.loads(r["before"])["facts"]):
                await self.store.execute("DELETE FROM dream_changes WHERE id = ?", (r["id"],))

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
            reason = None if r["undone_at"] else self._blocked(r, now)
            out[r["dream_id"]].append({
                "id": int(r["id"]), "kind": r["kind"], "fact_id": int(r["fact_id"]), "text": kept,
                "others": [t for t in texts if t], "undone_at": r["undone_at"],
                "can_undo": r["undone_at"] is None and reason is None, "reason": reason,
            })
        return out

    async def _now(self, ids: list[int]) -> dict[int, dict]:
        rows = await self.store.fetchall(f"SELECT * FROM facts WHERE id IN ({','.join('?' * len(ids))})", ids)
        return {int(r["id"]): dict(r) for r in rows}

    @staticmethod
    def _blocked(r: Any, now: dict[int, dict]) -> str | None:
        """Why this change can't be taken back: ``changed`` (the memory was edited, merged or deleted since) or
        ``expired`` (a short-term memory in it would have run out by now)."""
        kept = now.get(int(r["fact_id"]))
        others = [int(i) for i in json.loads(r["others"])]
        before = json.loads(r["before"])
        if r["kind"] == "language":  # the kept one was never changed, so only the copy matters
            copy = now.get(others[0])
            if copy is None or copy["status"] != "merged":
                return "changed"
            return "expired" if _over(copy["expires_at"]) else None
        if kept is None or kept["status"] != "active" or kept["state"] != "current":
            return "changed"
        if r["kind"] == "merged":
            after = json.loads(r["after"])["facts"][0]
            if kept["content"] != after["content"] or any(i in now for i in others):
                return "changed"
            return "expired" if any(_over(f["expires_at"]) for f in before["facts"]) else None
        if r["kind"] == "contradiction":
            old = now.get(others[0])
            if old is None or old["state"] != "superseded" or old["superseded_by"] != kept["id"]:
                return "changed"
            return "expired" if _over(old["expires_at"]) else None
        if kept["memory_type"] != "long-term":
            return "changed"
        return "expired" if _over(before["expires_at"]) else None

    # ------------------------------------------------------------------ undoing
    async def undo(self, change: int) -> str | None:
        """Take one change back. None when done, else why not (:meth:`_blocked`)."""
        r = await self.store.fetchone("SELECT * FROM dream_changes WHERE id = ? AND after IS NOT NULL", (change,))
        if r is None or r["undone_at"]:
            return "changed"
        fid, others = int(r["fact_id"]), [int(i) for i in json.loads(r["others"])]
        now = await self._now([fid, *others])
        reason = self._blocked(r, now)
        if reason is not None:
            return reason
        before = json.loads(r["before"])
        if r["kind"] == "merged":
            await self._unfold(fid, before, json.loads(r["after"]), now[fid])
        elif r["kind"] == "language":
            if await self.mem.unmerge(others[0]) is None:
                return "changed"
        elif r["kind"] == "contradiction":
            await self._unsettle(now[fid], now[others[0]], before)
        else:  # promoted: it has to come up again before it's kept
            await self.store.execute(
                "UPDATE facts SET memory_type = 'short-term', expires_at = ?, recall_count = 0, recall_keys = '[]',"
                " updated_at = ? WHERE id = ?",
                (before["expires_at"], before["updated_at"], fid),
            )
            self.mem.publish("UPDATE", fid, now[fid]["content"], reason="undone")
        await self.store.execute("UPDATE dream_changes SET undone_at = ? WHERE id = ?", (now_iso(), change))
        return None

    async def _write(self, statements: list[tuple[str, list]], texts: dict[int, str]) -> None:
        """Run ``statements`` and put the vectors of ``texts`` back, in one commit."""
        vecs = await self.mem._embed(list(texts.values()))  # also makes sure the vector table exists
        db, table = self.store.db, self.mem.vec.name
        try:
            for sql, params in statements:
                await db.execute(sql, params)
            for fid, vec in zip(texts, vecs, strict=True):
                await db.execute(f"DELETE FROM {table} WHERE rowid = ?", (fid,))
                await db.execute(f"INSERT INTO {table}(rowid, embedding) VALUES(?, ?)", (fid, pack(vec)))
            await db.commit()
        except BaseException:
            await db.rollback()
            raise

    async def _unfold(self, fid: int, before: dict, after: dict, now: dict) -> None:
        was = next(f for f in before["facts"] if int(f["id"]) == fid)
        back = [f for f in before["facts"] if int(f["id"]) != fid]
        restored = ["content", "topics", "memory_type", "expires_at", "previous_content", "recall_count", "recall_keys",
                    "updated_at"]
        if now["confidence"] == after["facts"][0]["confidence"]:  # unless the user confirmed it since
            restored.append("confidence")
        todo: list[tuple[str, list]] = [(
            f"UPDATE facts SET {', '.join(f'{c} = ?' for c in restored)} WHERE id = ?",
            [*(was.get(c) for c in restored), fid],
        )]
        own = {s["source"] for s in before["sources"] if int(s["fact_id"]) == fid}
        todo += [("DELETE FROM fact_sources WHERE fact_id = ? AND source = ?", [fid, s["source"]])
                 for s in after["sources"] if s["source"] not in own]
        for table, rows in (("facts", back), ("fact_sources", [s for s in before["sources"] if int(s["fact_id"]) != fid])):
            todo += [(f"INSERT INTO {table}({', '.join(x)}) VALUES({', '.join('?' * len(x))})", list(x.values()))
                     for x in rows]
        todo += [("UPDATE facts SET merged_into = ? WHERE id = ? AND status = 'merged' AND merged_into = ?",
                  [c["merged_into"], c["id"], fid]) for c in before["copies"]]
        await self._write(todo, {fid: was["content"], **{int(f["id"]): f["content"] for f in back}})
        ids = [fid, *(int(f["id"]) for f in back)]
        await self.mem.keep_apart([(a, b) for n, a in enumerate(ids) for b in ids[n + 1:]])
        self.mem.publish("UPDATE", fid, was["content"], reason="undone")
        for f in back:
            self.mem.publish("ADD", int(f["id"]), f["content"], reason="undone")

    async def _unsettle(self, kept: dict, old: dict, before: dict) -> None:
        todo: list[tuple[str, list]] = [(
            "UPDATE facts SET state = 'current', superseded_by = NULL, updated_at = ? WHERE id = ?",
            [before["updated_at"], old["id"]],
        )]
        if kept["previous_content"] == old["content"]:
            todo.append(("UPDATE facts SET previous_content = ? WHERE id = ?", [before["previous_content"], kept["id"]]))
        await self._write(todo, {int(old["id"]): old["content"]})
        await self.mem.keep_apart([(int(kept["id"]), int(old["id"]))])
        self.mem.publish("ADD", int(old["id"]), old["content"], reason="undone")
