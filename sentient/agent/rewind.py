"""Rewind a chat to an earlier message, or fork it to try something else (#188).

Nothing is deleted by either. **Rewinding** moves the message and everything after it into a chat of its own that the
chat list doesn't show (``sessions.rewound_from``), so the model no longer sees those turns, while Activity still shows
what Sentient did in them and Undo can put them back. **Forking** copies the turns up to a point into a new chat; the
copies carry ``messages.copied_from``, so nothing that counts or learns from messages takes them for new ones.

What the chat may do never gets looser this way: the outside-content mark and the visited sites stay (rewinding) or are
copied (forking), and "Allow for this chat" answers belong to the old chat only.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Iterator
from typing import Any

from sentient.agent import incognito, selections
from sentient.agent.rule_levels import is_handed_off
from sentient.memory import scopes as memory_scopes
from sentient.store.db import after_watermark, new_id, next_watermark, now_iso
from sentient.tools.base import Risk

COPIED = (
    "role", "content", "tool_calls", "tool_call_id", "name", "thinking", "attachments", "interjection", "memory_sources",
    "sources", "approval", "checks", "created_at",
)


class NotFound(LookupError):
    """There is no such chat, or no such message in it."""


class CantRewind(ValueError):
    """Not now, or not there; the text says why in plain words."""


async def _chat(app: Any, session_id: str) -> dict:
    session = await app.store.get_session(session_id)
    if session is None:
        raise NotFound("no such chat")
    if session["channel"] == "mcp":  # no message in it can be told apart from the user's own words (#443)
        raise CantRewind("Another app writes in this chat, so it can't be rewound or forked.")
    if app.agent is not None and app.agent.is_busy(session_id):
        raise CantRewind("Sentient is still replying in this chat. Stop the reply first.")
    return session


@contextlib.contextmanager
def _held(app: Any, session_id: str) -> Iterator[None]:
    """No reply runs or starts in the chat while its messages move: a message sent meanwhile waits for the end."""
    with contextlib.nullcontext(True) if app.agent is None else app.agent.hold(session_id) as free:
        if not free:
            raise CantRewind("Sentient is still replying in this chat. Stop the reply first.")
        yield


async def _row(app: Any, session_id: str, message_id: str) -> Any:
    row = await app.store.fetchone(
        "SELECT rowid, * FROM messages WHERE id = ? AND session_id = ?", (message_id, session_id)
    )
    if row is None:
        raise NotFound("no such message in this chat")
    return row


async def _refresh(app: Any, session_id: str) -> None:
    """The window reads the chat again."""
    app.bus.publish("session.updated", {"session_id": session_id, "messages": True})


async def rewind(app: Any, session_id: str, message_id: str) -> dict:
    """Take the user's message and everything after it out of the chat. ``{rewound_id, text, attachments, removed,
    done}``: the message to edit and send again, how many of the user's messages went, and how many things Sentient
    did in those turns (they stay done)."""
    await _chat(app, session_id)
    with _held(app, session_id):
        async with app.user_model.writing if app.user_model is not None else contextlib.nullcontext():
            return await _rewind(app, session_id, message_id)


async def _rewind(app: Any, session_id: str, message_id: str) -> dict:
    session, store = await _chat(app, session_id), app.store
    row = await _row(app, session_id, message_id)
    if row["role"] != "user" or row["interjection"]:
        raise CantRewind("You can go back to one of your own messages, not into the middle of a reply.")
    await app.subagents.cancel_for_session(session_id, since=row["created_at"])  # they would report to a turn that is gone
    where = "session_id = ? AND (created_at > ? OR (created_at = ? AND rowid >= ?))"
    after = (session_id, row["created_at"], row["created_at"], row["rowid"])
    gone = await store.fetchall(f"SELECT id, role, name, content, interjection FROM messages WHERE {where}", after)
    aside, now = new_id(), now_iso()
    keep = await _summary_without(store, session, where, after)
    await store.execute(
        "INSERT INTO sessions(id, title, channel, created_at, updated_at, archived, untrusted, incognito, memory_scope,"
        " rewound_from, context_summary, context_upto) VALUES(?,?,?,?,?,1,?,?,?,?,?,?)",
        (aside, session["title"], session["channel"], now, now, session["untrusted"], session["incognito"],
         session["memory_scope"], session_id, session["context_summary"], session["context_upto"]),
    )
    await store.execute(
        f"UPDATE rule_proposals SET session_id = ? WHERE message_id IN (SELECT id FROM messages WHERE {where})",
        (aside, *after),
    )
    await store.execute(f"UPDATE messages SET session_id = ? WHERE {where}", (aside, *after))
    if app.user_model is not None:  # a refresh that read them saves nothing, also when the chat is deleted meanwhile
        app.user_model.taken_back.update(r["id"] for r in gone if r["role"] == "user")
    # Without one it is written again from what is left. The one looked at above, as another may have been stored meanwhile.
    summary = (session["context_summary"], session["context_upto"]) if keep else (None, None)
    await store.execute(
        "UPDATE sessions SET context_summary = ?, context_upto = ?, updated_at = ? WHERE id = ?", (*summary, now, session_id)
    )
    await _refresh(app, session_id)
    return {
        "rewound_id": aside,
        "text": "" if row["name"] else row["content"] or "",  # another app's words never become the user's (#211)
        "attachments": json.loads(row["attachments"]) if row["attachments"] and not row["name"] else [],
        "removed": sum(1 for r in gone if r["role"] == "user" and not r["interjection"]),
        "done": sum(1 for r in gone if r["role"] == "tool" and _did_something(app, r)),
    }


async def _summary_without(store: Any, session: dict, where: str, params: tuple) -> bool:
    """The chat's summary holds none of these messages."""
    if not session["context_summary"] or not session["context_upto"]:
        return False
    later, mark = after_watermark(session["context_upto"], "created_at", "rowid")
    return await store.fetchone(f"SELECT 1 FROM messages WHERE {where} AND NOT ({later}) LIMIT 1", (*params, *mark)) is None


def _did_something(app: Any, row: Any) -> bool:
    """A tool result that changed something (sent, wrote, ran, set a reminder, saved a memory): it didn't fail, and
    wasn't handed to the user to do."""
    tool = app.registry.get(str(row["name"] or ""))
    if tool is None or tool.risk < Risk.write or tool.name.startswith("delegate_"):  # what a helper only read is no change
        return False
    try:
        result = json.loads(row["content"] or "")
    except ValueError:
        return True
    return not (isinstance(result, dict) and (result.get("error") or is_handed_off(result)))


async def undo(app: Any, session_id: str, rewound_id: str) -> None:
    """Put the turns of a rewind back, as long as nothing new was said in the chat. After several, the newest first."""
    await _chat(app, session_id)
    with _held(app, session_id):
        await _undo(app, session_id, rewound_id)


async def _undo(app: Any, session_id: str, rewound_id: str) -> None:
    store = app.store
    aside = await store.get_session(rewound_id)
    if aside is None or aside["rewound_from"] != session_id:
        raise NotFound("those messages are not there any more")
    newer = await store.fetchone(  # a helper started before then may still report back: that isn't the user going on
        "SELECT 1 FROM messages WHERE session_id = ? AND created_at >= ? AND role = 'user' LIMIT 1",
        (session_id, aside["created_at"]),
    )
    if newer is not None:
        raise CantRewind("The chat went on since then, so the old messages can't be put back.")
    # its summary may hold turns that a later rewind took out
    later = await store.fetchone(
        "SELECT 1 FROM sessions WHERE rewound_from = ? AND rowid > (SELECT rowid FROM sessions WHERE id = ?) LIMIT 1",
        (session_id, rewound_id),
    )
    if later is not None:
        raise CantRewind("You went back further since then. Undo that first.")
    back = await store.fetchall("SELECT id FROM messages WHERE session_id = ?", (rewound_id,))
    await store.execute("UPDATE messages SET session_id = ? WHERE session_id = ?", (session_id, rewound_id))
    if app.user_model is not None:
        app.user_model.taken_back.difference_update(r["id"] for r in back)
    await store.execute("UPDATE rule_proposals SET session_id = ? WHERE session_id = ?", (session_id, rewound_id))
    await store.execute(
        "UPDATE sessions SET context_summary = ?, context_upto = ? WHERE id = ?",
        (aside["context_summary"], aside["context_upto"], session_id),
    )
    await store.delete_session(rewound_id)
    await _refresh(app, session_id)


async def fork(app: Any, session_id: str, message_id: str | None = None) -> str:
    """A new chat with this one's turns up to and including the turn ``message_id`` is in (all of them without one)."""
    await _chat(app, session_id)
    with _held(app, session_id):  # no rewind between the reads
        session, rows, keep = await _to_copy(app, session_id, message_id)
    store = app.store
    new = await store.create_session(
        channel="desktop", title=await _fork_title(app, session["title"]), incognito=bool(session["incognito"]),
        model=session["model"], memory_scope=memory_scopes.of_session(app.config, session),
    )
    await store.execute(
        "UPDATE sessions SET untrusted = ?, visited_hosts = ? WHERE id = ?",
        (session["untrusted"], session["visited_hosts"], new),
    )
    if session["incognito"]:  # its files are deleted with it, so the new chat gets its own (#291, #332)
        rows = await asyncio.to_thread(_own_files, rows, session_id, new)
    ids = {r["rowid"]: new_id() for r in rows}
    marks = ",".join("?" * (len(COPIED) + 4))
    await store.db.executemany(
        f"INSERT INTO messages(id, session_id, copied_from, summarized, {', '.join(COPIED)}) VALUES({marks})",
        [(ids[r["rowid"]], new, r["copied_from"] or r["id"], 1, *(r[c] for c in COPIED)) for r in rows],
    )
    await store.db.executemany(  # the original can be deleted while the copy lives on
        "INSERT INTO app_results(message_id, result) SELECT ?, result FROM app_results WHERE message_id = ?",
        [(ids[r["rowid"]], r["id"]) for r in rows if r["role"] == "tool"],
    )
    if keep:  # its mark names the last messages it holds: here their copies
        _sql, mark = after_watermark(session["context_upto"], "created_at", "rowid")
        read = [ids[r["rowid"]] for r in rows if r["rowid"] in mark[2:]]
        copies = await store.fetchall(f"SELECT rowid, created_at FROM messages WHERE id IN ({','.join('?' * len(read))})", tuple(read))
        await store.execute(
            "UPDATE sessions SET context_summary = ?, context_upto = ? WHERE id = ?",
            (session["context_summary"], next_watermark(None, copies, "created_at", "rowid") or session["context_upto"], new),
        )
    await store.db.commit()
    app.bus.publish("session.updated", {"session_id": new, "messages": True})
    return new


async def _to_copy(app: Any, session_id: str, message_id: str | None) -> tuple[dict, list[Any], bool]:
    """The chat, its messages for the fork, and whether its summary tells of nothing else."""
    session, store = await _chat(app, session_id), app.store
    rows = await store.fetchall(
        "SELECT rowid, * FROM messages WHERE session_id = ? ORDER BY created_at, rowid", (session_id,)
    )
    if message_id is not None:
        at = next((i for i, r in enumerate(rows) if r["id"] == message_id), None)
        if at is None:
            raise NotFound("no such message in this chat")
        end = next((i for i in range(at + 1, len(rows)) if rows[i]["role"] == "user" and not rows[i]["interjection"]), len(rows))
        rows = rows[:end]
    if not rows:
        raise CantRewind("There is nothing in this chat to fork yet.")
    last = rows[-1]
    return session, rows, await _summary_without(
        store, session, "session_id = ? AND (created_at > ? OR (created_at = ? AND rowid > ?))",
        (session_id, last["created_at"], last["created_at"], last["rowid"]),
    )


def _own_files(rows: list[Any], old: str, new: str) -> list[dict]:
    """Copies of the files an incognito chat keeps for itself, and the messages naming those copies instead."""
    out = [dict(r) for r in rows]
    renamed = selections.copy({n for r in out for n in selections.names(r["attachments"])})
    if incognito.copy_outputs(old, new, "\n".join(str(r[c]) for r in out for c in ("content", "tool_calls") if r[c])):
        renamed[incognito.outputs_folder(old)] = incognito.outputs_folder(new)
    for r in out:
        if r["attachments"]:  # a name may be stored with a backslash
            files = (str(n).replace("\\", "/").lstrip("/") for n in json.loads(r["attachments"]))
            r["attachments"] = json.dumps([renamed.get(n, n) for n in files])
        for column in ("content", "tool_calls", "sources"):
            for was, now in renamed.items():
                if r[column]:
                    r[column] = r[column].replace(was, now)
    return out


async def _fork_title(app: Any, title: str | None) -> str | None:
    """"Trip to Goa (2)", then "(3)": the next number no chat has yet."""
    name = (title or "").strip()
    if not name:
        return None
    head, _, tail = name.rpartition(" (")
    base = head if head and tail.endswith(")") and tail[:-1].isdigit() else name
    taken = {r["title"] for r in await app.store.fetchall("SELECT title FROM sessions WHERE title LIKE ?", (f"{base[:40]}%",))}
    return next(t for n in range(2, len(taken) + 4) if (t := f"{base[:110]} ({n})") not in taken)
