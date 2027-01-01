"""Async SQLite store with sqlite-vec loaded.

One connection per process is plenty for a single-user desktop app; WAL mode
lets the UI read while a task run writes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import uuid
from collections.abc import Awaitable, Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite

from sentient import paths
from sentient.store import migrations

log = logging.getLogger(__name__)

_SCHEMA = Path(__file__).with_name("schema.sql")
_PKG_ROOT = Path(__file__).resolve().parents[1]
# The schema version: the highest numbered step in sentient/store/migrations, never typed by hand (ADR 0030). A
# database opened with another version gets a snapshot first (issue #151).
MIGRATIONS = migrations.discover()
SCHEMA_VERSION = MIGRATIONS[-1].number
# Feature packages own their tables. Each file must be idempotent. Order matters for foreign keys.
PACKAGE_SCHEMAS = [
    "tasks", "integrations", "proactivity", "evolution", "voice", "memory", "nodes", "channels", "browser", "sandbox",
    "folders", "reminders", "snapshots", "meetings",
]


# SQL condition: the chat ``col`` names is not incognito (#154). Learning, summaries and history search use it so an
# incognito chat is never read back. ``.format(col="m.session_id")``.
# ... nor do the turns a rewind took out of a chat (#188)
NOT_SET_ASIDE = (
    "NOT EXISTS (SELECT 1 FROM sessions aside WHERE aside.id = {col}"
    " AND (aside.incognito = 1 OR aside.rewound_from IS NOT NULL))"
)


# SQL condition for a message ``m``: of a message and its copies in forked chats (#188) only one is found, the original
# or, when that is set aside or deleted, the oldest copy that isn't.
ONE_OF_ITS_COPIES = (
    "(m.copied_from IS NULL OR NOT EXISTS (SELECT 1 FROM messages twin"
    " WHERE (twin.id = m.copied_from OR (twin.copied_from = m.copied_from AND twin.rowid < m.rowid))"
    f" AND {NOT_SET_ASIDE.format(col='twin.session_id')}))"
)


def _chat_snippet(excerpt: str) -> str:
    # FTS5 counts tokens, so even a ten-token excerpt can exceed the preview. Leave room for the first match.
    match = excerpt.find("\x01")
    text = excerpt.replace("\x01", "")
    if len(text) > 240 and match > 40:
        text = "..." + text[match - 40:]
    return text[:240]


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def new_id() -> str:
    return uuid.uuid4().hex


# ---------------------------------------------------------------- watermarks (#236)
# Rows saved in the same clock tick share a timestamp (Windows' clock moves about every 15.6 ms), so "newer than the
# last timestamp seen" skips a row saved in that tick after the read. A watermark keeps the newest timestamp read and
# the ids already read at it, as JSON: {"at": "<iso>", "ids": [...]}. A plain timestamp (from an older build, or a
# starting point) means "strictly newer than this".


def _read_mark(mark: str | None) -> tuple[str, list]:
    if not mark:
        return "", []
    try:
        data = json.loads(mark)
    except ValueError:
        return mark, []
    if isinstance(data, dict):
        return str(data.get("at") or ""), list(data.get("ids") or [])
    return mark, []


def after_watermark(mark: str | None, ts_col: str, id_col: str) -> tuple[str, list]:
    """SQL condition and parameters for rows after ``mark``: newer than its timestamp, or at it and not read yet."""
    at, ids = _read_mark(mark)
    if not ids:
        return f"{ts_col} > ?", [at]
    marks = ",".join("?" * len(ids))
    return f"({ts_col} > ? OR ({ts_col} = ? AND {id_col} NOT IN ({marks})))", [at, at, *ids]


def next_watermark(mark: str | None, rows: Iterable[Any], ts_key: str, id_key: str) -> str | None:
    """The watermark after reading ``rows`` (each with ``ts_key`` and ``id_key``): their newest timestamp and the ids
    read at it, kept together with ``mark``'s ids when the timestamp did not move. ``mark`` itself when no rows."""
    rows = list(rows)
    if not rows:
        return mark
    at = max(str(r[ts_key]) for r in rows)
    ids = [r[id_key] for r in rows if str(r[ts_key]) == at]
    old_at, old_ids = _read_mark(mark)
    if old_at == at:
        ids = [*old_ids, *(i for i in ids if i not in old_ids)]
    return json.dumps({"at": at, "ids": ids})


async def _load_vec(db: aiosqlite.Connection) -> bool:
    try:
        import sqlite_vec

        await db.enable_load_extension(True)
        await db.load_extension(sqlite_vec.loadable_path())
        await db.enable_load_extension(False)
        return True
    except Exception as exc:  # pragma: no cover - platform dependent
        import logging

        logging.getLogger(__name__).warning("sqlite-vec failed to load: %s", exc)
        return False


def _peek_version(path: Path) -> tuple[bool, int]:
    """(has tables, user_version) of a database file, before anything changes it."""
    if not path.exists():
        return False, 0
    con = sqlite3.connect(path, timeout=30)
    try:
        tables = con.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'").fetchone()[0]
        return bool(tables), int(con.execute("PRAGMA user_version").fetchone()[0])
    finally:
        con.close()


class Store:
    def __init__(self, path: Path | None = None, *, before_migration: Callable[[str], Awaitable[None]] | None = None):
        self.path = path or paths.db_file()
        self._db: aiosqlite.Connection | None = None
        self.vec_available = False
        # called once, before the first change to an existing database (a snapshot, issue #151)
        self.before_migration = before_migration
        self._existing = False
        self._snapshot_taken = False

    async def _before_migration(self, reason: str) -> None:
        if not self._existing or self._snapshot_taken or self.before_migration is None:
            return
        self._snapshot_taken = True
        try:
            await self.before_migration(reason)
        except Exception:  # a failed snapshot never keeps Sentient from starting
            log.exception("could not take a snapshot before updating the database")

    # ------------------------------------------------------------------ lifecycle
    async def open(self) -> Store:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._existing, version = await asyncio.to_thread(_peek_version, self.path)
        if self._existing and version != SCHEMA_VERSION:
            await self._before_migration(f"before updating the database (version {version} to {SCHEMA_VERSION})")
        self._db = await aiosqlite.connect(self.path)
        self._db.row_factory = aiosqlite.Row
        self.vec_available = await _load_vec(self._db)
        if self._existing and version < SCHEMA_VERSION:
            # columns first, so the schema files' indexes find them; the files then add whatever tables are missing
            await migrations.migrate(self, version, MIGRATIONS)
        # a new database is made from these alone (they hold the whole current shape)
        await self._db.executescript(_SCHEMA.read_text(encoding="utf-8"))
        for pkg in PACKAGE_SCHEMAS:
            extra = _PKG_ROOT / pkg / "schema.sql"
            if extra.exists():
                await self._db.executescript(extra.read_text(encoding="utf-8"))
        # A changed message in the keyword index, in one step with the change. For this connection only: an older Sentient
        # that opens the file keeps the index itself, and doing it twice would break it.
        await self._db.execute(
            "CREATE TEMP TRIGGER messages_au AFTER UPDATE OF content ON main.messages BEGIN"
            " INSERT INTO messages_fts(messages_fts, rowid, content) VALUES('delete', old.rowid, old.content);"
            " INSERT INTO messages_fts(rowid, content) VALUES(new.rowid, new.content); END"
        )
        await self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        await self._db.commit()
        return self

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    @property
    def db(self) -> aiosqlite.Connection:
        assert self._db is not None, "Store is not open"
        return self._db

    # ------------------------------------------------------------------ helpers
    async def execute(self, sql: str, params: Iterable[Any] = ()) -> aiosqlite.Cursor:
        cur = await self.db.execute(sql, tuple(params))
        await self.db.commit()
        return cur

    async def fetchone(self, sql: str, params: Iterable[Any] = ()) -> aiosqlite.Row | None:
        async with self.db.execute(sql, tuple(params)) as cur:
            return await cur.fetchone()

    async def fetchall(self, sql: str, params: Iterable[Any] = ()) -> list[aiosqlite.Row]:
        async with self.db.execute(sql, tuple(params)) as cur:
            return list(await cur.fetchall())

    async def columns(self, table: str) -> set[str]:
        """The column names of ``table``; empty when there is no such table."""
        async with self.db.execute(f"PRAGMA table_info({table})") as cur:
            return {r[1] for r in await cur.fetchall()}

    async def ensure_column(self, table: str, column: str, decl: str) -> None:
        """Add a column if the table exists and lacks it. Migration steps use this (sentient/store/migrations)."""
        cols = await self.columns(table)
        if cols and column not in cols:
            await self._before_migration(f"before adding {column} to {table}")
            await self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    async def get_meta(self, key: str) -> str | None:
        row = await self.fetchone("SELECT value FROM meta WHERE key = ?", (key,))
        return row["value"] if row else None

    async def set_meta(self, key: str, value: str) -> None:
        await self.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    # ------------------------------------------------------------------ sessions & messages
    async def create_session(
        self,
        channel: str = "web",
        title: str | None = None,
        *,
        incognito: bool = False,
        model: str | None = None,
        memory_scope: str | None = None,
        node_id: str | None = None,
    ) -> str:
        """A new chat. ``node_id``: the paired device it was started on (#153)."""
        sid = new_id()
        ts = now_iso()
        await self.execute(
            "INSERT INTO sessions(id, title, channel, created_at, updated_at, incognito, model, memory_scope, node_id)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (sid, title, channel, ts, ts, int(bool(incognito)), model or None, memory_scope or None, node_id or None),
        )
        return sid

    async def set_session_scope(self, session_id: str, scope: str | None) -> bool:
        """The memories one chat uses (#155); None makes it follow its app's scope, else personal. False: no such chat."""
        cur = await self.execute("UPDATE sessions SET memory_scope = ? WHERE id = ?", (scope or None, session_id))
        return cur.rowcount > 0

    async def set_session_model(self, session_id: str, model: str | None) -> bool:
        """Pick the model for one chat (#312); None (or "") makes it follow the default again. False: no such chat."""
        cur = await self.execute("UPDATE sessions SET model = ? WHERE id = ?", (model or None, session_id))
        return cur.rowcount > 0

    async def is_incognito(self, session_id: str | None) -> bool:
        """True for an incognito chat (#154): nothing is learned from it and it is deleted when closed."""
        if not session_id:
            return False
        row = await self.fetchone("SELECT incognito FROM sessions WHERE id = ?", (session_id,))
        return bool(row and row["incognito"])

    async def incognito_sessions(self, idle_before: str | None = None) -> list[str]:
        """Ids of incognito chats, or only those last used before ``idle_before`` (ISO time). Turns taken out of a chat by
        a rewind (#188) are never idle on their own: they go with their chat."""
        if idle_before is None:
            rows = await self.fetchall("SELECT id FROM sessions WHERE incognito = 1")
        else:
            rows = await self.fetchall(
                "SELECT id FROM sessions WHERE incognito = 1 AND rewound_from IS NULL AND updated_at < ?", (idle_before,)
            )
        return [r["id"] for r in rows]

    async def touch_session(self, session_id: str, title: str | None = None) -> None:
        if title:
            await self.execute(
                "UPDATE sessions SET updated_at = ?, title = COALESCE(title, ?) WHERE id = ?",
                (now_iso(), title, session_id),
            )
        else:
            await self.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now_iso(), session_id))

    async def list_sessions(self, limit: int = 50) -> list[dict]:
        rows = await self.fetchall(
            "SELECT * FROM sessions WHERE archived = 0 ORDER BY updated_at DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in rows]

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str | None,
        *,
        tool_calls: list[dict] | None = None,
        tool_call_id: str | None = None,
        name: str | None = None,
        thinking: str | None = None,
        attachments: list[str] | None = None,
        interjection: bool = False,
        memory_sources: list[dict] | None = None,
        sources: list[dict] | None = None,
        approval: dict | None = None,
        checks: list[dict] | None = None,
        app_result: str | None = None,
    ) -> str:
        """``app_result``: JSON of what an MCP server answered, kept for its own page (#190)."""
        mid = new_id()
        await self.execute(
            "INSERT INTO messages(id, session_id, role, content, tool_calls, tool_call_id, name, thinking, attachments,"
            " interjection, memory_sources, sources, approval, checks, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                mid,
                session_id,
                role,
                content,
                json.dumps(tool_calls) if tool_calls else None,
                tool_call_id,
                name,
                thinking,
                json.dumps(attachments) if attachments else None,
                int(bool(interjection)),
                json.dumps(memory_sources, ensure_ascii=False) if memory_sources else None,
                json.dumps(sources, ensure_ascii=False) if sources else None,
                json.dumps(approval, ensure_ascii=False) if approval else None,
                json.dumps(checks, ensure_ascii=False) if checks else None,
                now_iso(),
            ),
        )
        if app_result is not None:
            await self.execute("INSERT INTO app_results(message_id, result) VALUES(?, ?)", (mid, app_result))
        await self.touch_session(session_id)
        return mid

    async def set_message_content(self, rowid: int, content: str) -> None:
        """Replace a message's text. The keyword index follows (``messages_au``)."""
        await self.execute("UPDATE messages SET content = ? WHERE rowid = ?", (content, rowid))

    async def used_call_ids(self, session_id: str, call_ids: list[str]) -> set[str]:
        """Which of ``call_ids`` a call of this chat already has."""
        rows = await self.fetchall(
            "SELECT DISTINCT tool_call_id FROM messages WHERE session_id = ? AND role = 'tool'"
            f" AND tool_call_id IN ({','.join('?' * len(call_ids))})", (session_id, *call_ids),
        )
        return {r["tool_call_id"] for r in rows}

    async def app_result(self, tool: str, call_id: str, session_id: str | None = None) -> dict | None:
        """What the server answered to one call of ``tool``."""
        row = await self.fetchone(
            "SELECT a.result FROM messages m JOIN app_results a ON a.message_id = m.id"
            " WHERE m.tool_call_id = ? AND m.role = 'tool' AND m.name = ? AND (? IS NULL OR m.session_id = ?)"
            " ORDER BY m.created_at DESC, m.rowid DESC LIMIT 1",
            (call_id, tool, session_id, session_id),
        )
        return json.loads(row["result"]) if row is not None else None

    async def recent_messages(self, session_id: str, limit: int) -> list[dict]:
        rows = await self.fetchall(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (session_id, limit),
        )
        out = []
        for r in reversed(rows):
            d = dict(r)
            d["tool_calls"] = json.loads(d["tool_calls"]) if d["tool_calls"] else None
            d["attachments"] = json.loads(d["attachments"]) if d.get("attachments") else []
            d["interjection"] = bool(d.get("interjection"))
            d["memory_sources"] = json.loads(d["memory_sources"]) if d.get("memory_sources") else []
            d["sources"] = json.loads(d["sources"]) if d.get("sources") else []
            d["approval"] = json.loads(d["approval"]) if d.get("approval") else None
            d["checks"] = json.loads(d["checks"]) if d.get("checks") else []
            out.append(d)
        return out

    async def get_session(self, session_id: str) -> dict | None:
        row = await self.fetchone("SELECT * FROM sessions WHERE id = ?", (session_id,))
        return dict(row) if row else None

    async def count_messages(self, session_id: str) -> int:
        row = await self.fetchone("SELECT COUNT(*) AS n FROM messages WHERE session_id = ?", (session_id,))
        return int(row["n"]) if row else 0

    async def search_messages(self, query: str, limit: int = 10, *, chat_only: bool = False) -> list[dict]:
        """Keyword search over past chats. Incognito chats (#154) and a chat's ``event`` rows are never found."""
        # The desktop needs visible turns before LIMIT and a short excerpt. The history tool reads full rows.
        columns = "m.*"
        roles = "m.role != 'event'"
        if chat_only:
            columns = (
                "m.id, m.session_id, m.role, m.created_at,"
                " snippet(messages_fts, 0, char(1), '', '...', 10) AS snippet"
            )
            roles = "m.role IN ('user', 'assistant')"
        rows = await self.fetchall(
            f"SELECT {columns} FROM messages_fts f JOIN messages m ON m.rowid = f.rowid"
            f" WHERE messages_fts MATCH ? AND {roles} AND {NOT_SET_ASIDE.format(col='m.session_id')}"
            f" AND {ONE_OF_ITS_COPIES}"
            " ORDER BY rank LIMIT ?",
            (query, limit),
        )
        hits = [dict(r) for r in rows]
        if chat_only:
            for hit in hits:
                hit["snippet"] = _chat_snippet(hit["snippet"])
        return hits

    # ------------------------------------------------------------------ notifications
    async def add_notification(self, kind: str, body: str, title: str | None = None, payload: dict | None = None) -> str:
        """Low-level insert. Services should call ``app.notify(...)`` instead, which also
        publishes ``notification.new`` to the desktop UI."""
        nid = new_id()
        await self.execute(
            "INSERT INTO notifications(id, kind, title, body, payload, created_at) VALUES(?,?,?,?,?,?)",
            (nid, kind, title, body, json.dumps(payload) if payload else None, now_iso()),
        )
        return nid

    async def record_usage(
        self, model: str, prompt_tokens: int, completion_tokens: int, *, role: str | None = None, source: str = "chat",
        cost_usd: float | None = None,
    ) -> None:
        await self.execute(
            "INSERT INTO usage(model, role, source, prompt_tokens, completion_tokens, cost_usd, created_at)"
            " VALUES(?,?,?,?,?,?,?)",
            (model, role, source, prompt_tokens, completion_tokens, cost_usd, now_iso()),
        )

    async def delete_session(self, session_id: str) -> None:
        await self.execute("DELETE FROM subagents WHERE session_id = ?", (session_id,))
        await self.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    async def rename_session(self, session_id: str, title: str) -> None:
        await self.execute("UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?", (title, now_iso(), session_id))
