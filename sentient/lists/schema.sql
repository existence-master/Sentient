-- Lists the user keeps: shopping, packing, books to read (#690). Idempotent; applied by Store.open().

CREATE TABLE IF NOT EXISTS lists (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,                -- as shown: "Shopping"
    name_key    TEXT NOT NULL,                -- as compared: "shopping" for "my shopping list"
    source      TEXT NOT NULL DEFAULT '',     -- as on list_items, for a name that isn't an everyday one
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    deleted_at  TEXT                          -- deleted, and forgotten after a while: Undo brings it back until then
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_lists_name ON lists(name_key) WHERE deleted_at IS NULL;

CREATE TABLE IF NOT EXISTS list_items (
    id          TEXT PRIMARY KEY,
    list_id     TEXT NOT NULL REFERENCES lists(id) ON DELETE CASCADE,
    text        TEXT NOT NULL,
    source      TEXT NOT NULL DEFAULT '',     -- where outside content came from when the model wrote it ("Gmail"), else ''
    created_at  TEXT NOT NULL,
    done_at     TEXT,                         -- ticked off
    deleted_at  TEXT
);
CREATE INDEX IF NOT EXISTS idx_list_items_list ON list_items(list_id);
