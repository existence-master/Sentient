-- Memory package tables (idempotent). Executed by sentient.memory.schema.ensure_memory_schema.
-- The core `facts` and `summaries` tables live in sentient/store/schema.sql.

-- Keyword index over facts for hybrid (FTS5 + vector) recall.
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    content, content='facts', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS facts_fts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS facts_fts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;
CREATE TRIGGER IF NOT EXISTS facts_fts_au AFTER UPDATE OF content ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content) VALUES ('delete', old.id, old.content);
    INSERT INTO facts_fts(rowid, content) VALUES (new.id, new.content);
END;

-- Dialectic user model: evolving insights about the user.
CREATE TABLE IF NOT EXISTS user_insights (
    rid         INTEGER PRIMARY KEY AUTOINCREMENT,     -- rowid mirrored by user_insights_vec
    id          TEXT NOT NULL UNIQUE,
    dimension   TEXT NOT NULL DEFAULT 'context',
    statement   TEXT NOT NULL,
    confidence  REAL NOT NULL DEFAULT 0.5,
    status      TEXT NOT NULL DEFAULT 'active',       -- active | confirmed | disputed | retired | pending (held for review)
    source      TEXT NOT NULL DEFAULT 'inferred',     -- inferred | user
    evidence    TEXT NOT NULL DEFAULT '[]',           -- JSON [{kind, ref, quote, at}]
    review      TEXT,                                 -- JSON {from, snippet, session_id} while held for review
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_user_insights_status ON user_insights(status);

CREATE TABLE IF NOT EXISTS user_questions (
    id          TEXT PRIMARY KEY,
    question    TEXT NOT NULL,
    insight_id  TEXT REFERENCES user_insights(id) ON DELETE CASCADE,
    status      TEXT NOT NULL DEFAULT 'open',         -- open | answered | dismissed
    answer      TEXT,
    created_at  TEXT NOT NULL,
    answered_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_user_questions_status ON user_questions(status);

-- Nightly consolidation runs.
CREATE TABLE IF NOT EXISTS dreams (
    id          TEXT PRIMARY KEY,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    status      TEXT NOT NULL DEFAULT 'running',      -- running | completed | error
    trigger     TEXT NOT NULL DEFAULT 'manual',       -- schedule | manual
    stats       TEXT NOT NULL DEFAULT '{}',
    journal_md  TEXT NOT NULL DEFAULT '',
    error       TEXT
);
CREATE INDEX IF NOT EXISTS idx_dreams_started ON dreams(started_at);

-- What each dream changed, for the diary and to take it back (#181, sentient/memory/undo.py). A merge keeps a copy of
-- the memories it folded in ``before``; deleting any of them, or the memory they went into, deletes the row.
CREATE TABLE IF NOT EXISTS dream_changes (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    dream_id   TEXT NOT NULL REFERENCES dreams(id) ON DELETE CASCADE,
    kind       TEXT NOT NULL,                         -- merged | language | contradiction | promoted
    fact_id    INTEGER NOT NULL,                      -- the memory that stayed
    others     TEXT NOT NULL DEFAULT '[]',            -- JSON: the ids of the memories that went
    before     TEXT NOT NULL,                         -- JSON: what is needed to put them back
    after      TEXT,                                  -- JSON; NULL until the change has really happened
    at         TEXT NOT NULL,
    undone_at  TEXT
);
CREATE INDEX IF NOT EXISTS idx_dream_changes_dream ON dream_changes(dream_id);

-- What an import from another assistant has already read (issue #156): a conversation, note or memory summary is
-- read once, so importing a newer export of the same account only reads what's new.
CREATE TABLE IF NOT EXISTS memory_import_seen (
    app         TEXT NOT NULL,                        -- chatgpt | claude | openclaw
    item        TEXT NOT NULL,                        -- the export's own key: conv:<id>:<messages>, note:<file>:<hash>
    imported_at TEXT NOT NULL,
    PRIMARY KEY (app, item)
);

-- Every other place a fact came from (#153). A fact's own ``facts.source`` is its first source; a fact learned again
-- somewhere else (a duplicate skipped, an update, a merge) gets that place here, so forgetting one source keeps a fact
-- another source still backs. Sources: conversation | manual | file:<name> | channel:<id> | device:<node id> |
-- app:<plugin id> | folder:<folder id> | ...
CREATE TABLE IF NOT EXISTS fact_sources (
    fact_id    INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
    source     TEXT NOT NULL,
    linked_at  TEXT NOT NULL,
    merged_from INTEGER,                  -- the fact whose merge brought this link (#353, #181): undoing that merge removes it
    ref        TEXT,                      -- JSON: exactly where this source said it (#152), as facts.source_ref
    PRIMARY KEY (fact_id, source)
);
CREATE INDEX IF NOT EXISTS idx_fact_sources_source ON fact_sources(source);

-- "Also forget what Sentient learned from it" (#153): one row per source forgotten when it was disconnected, for the
-- Activity timeline. ``counts`` is JSON {memories, shared, chats, messages, summaries, items, results}.
CREATE TABLE IF NOT EXISTS memory_forgets (
    id         TEXT PRIMARY KEY,
    source     TEXT NOT NULL,
    label      TEXT NOT NULL,
    counts     TEXT NOT NULL,
    at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_forgets_at ON memory_forgets(at);

-- Cleanup an erase could not finish (#462): the memory row is gone but one derived step failed once (a locked
-- file, a transient database error). One row per unfinished erase, replayed by memory upkeep until it succeeds.
-- ``payload`` is JSON {ids, texts, refs} exactly as erase() computed them.
CREATE TABLE IF NOT EXISTS pending_erase (
    id      INTEGER PRIMARY KEY,
    fact_id INTEGER NOT NULL,
    payload TEXT NOT NULL,
    at      TEXT NOT NULL,
    -- 0 until the memory row itself is confirmed gone: upkeep only replays
    -- completed erases, so a concurrent drain can never strip a live memory's
    -- derived data while its delete is still running (#462).
    complete INTEGER NOT NULL DEFAULT 0
);
