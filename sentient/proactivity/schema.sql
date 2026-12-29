-- Owned by sentient.proactivity. Loaded by Store.open() after the core schema. Idempotent.

-- Poll state per watched source (gmail, gcalendar, ...).
CREATE TABLE IF NOT EXISTS proactive_sources (
    source          TEXT PRIMARY KEY,
    connected       INTEGER NOT NULL DEFAULT 0,
    last_poll_at    TEXT,
    last_success_at TEXT,
    last_error      TEXT,
    items_seen      INTEGER NOT NULL DEFAULT 0,
    updated_at      TEXT
);

-- Dedupe of polled items (v2 processed_items). The item JSON is kept for the heartbeat.
CREATE TABLE IF NOT EXISTS proactive_seen (
    source      TEXT NOT NULL,
    item_id     TEXT NOT NULL,
    event_type  TEXT,
    item        TEXT,
    starts_at   TEXT,                 -- calendar events: start time (UTC ISO) for the heartbeat
    seen_at     TEXT NOT NULL,
    PRIMARY KEY (source, item_id)
);
CREATE INDEX IF NOT EXISTS idx_proactive_seen_start ON proactive_seen(source, starts_at);

-- Learned feedback per suggestion type (v2 user_proactive_preferences).
CREATE TABLE IF NOT EXISTS proactive_preferences (
    suggestion_type TEXT PRIMARY KEY,
    score           INTEGER NOT NULL DEFAULT 0,
    approvals       INTEGER NOT NULL DEFAULT 0,
    dismissals      INTEGER NOT NULL DEFAULT 0,
    updated_at      TEXT NOT NULL
);

-- Canonical suggestion types (v2 proactive_suggestion_templates + types learned since).
CREATE TABLE IF NOT EXISTS proactive_suggestion_types (
    type_name   TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    builtin     INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT
);
INSERT OR IGNORE INTO proactive_suggestion_types(type_name, description, builtin, created_at) VALUES
    ('draft_meeting_confirmation_email', 'Drafts an email to confirm a meeting, check availability, or ask for an agenda.', 1, '2026-09-15T00:00:00+00:00'),
    ('schedule_calendar_event', 'Creates a new event on the user''s calendar based on details from a message.', 1, '2026-09-15T00:00:00+00:00'),
    ('create_follow_up_task', 'Creates a new task in the user''s task list to follow up on a specific item or conversation.', 1, '2026-09-15T00:00:00+00:00'),
    ('summarize_document_or_thread', 'Summarizes a long document, email thread, or message chain for the user.', 1, '2026-09-15T00:00:00+00:00'),
    ('follow_up_reply', 'Drafts a reply to an email that has been waiting on the user for days.', 1, '2026-10-09T00:00:00+00:00'),
    ('calendar_change', 'Points out that something on today''s calendar moved or changed.', 1, '2026-12-27T00:00:00+00:00'),
    ('dismissed_item_changed', 'Brings back something the user dismissed because it really changed since.', 1, '2026-12-28T00:00:00+00:00'),
    ('flight_check_in', 'Checks the user in for a flight when online check-in opens.', 1, '2026-12-29T00:00:00+00:00'),
    ('subscription_renewal', 'Asks whether to keep or cancel something before it renews.', 1, '2026-12-29T00:00:00+00:00'),
    ('reservation_to_cancel', 'Asks whether a reservation is still needed while cancelling it is free.', 1, '2026-12-29T00:00:00+00:00'),
    ('refund_check', 'Checks that a promised refund arrived.', 1, '2026-12-29T00:00:00+00:00'),
    ('price_drop', 'Looks at something the user watches that got cheaper, and asks before buying.', 1, '2026-12-29T00:00:00+00:00'),
    ('form_to_fill', 'Prepares a form somebody asked the user to fill in.', 1, '2026-12-29T00:00:00+00:00'),
    ('invoice_to_send', 'Prepares an invoice somebody is waiting for.', 1, '2026-12-29T00:00:00+00:00'),
    ('follow_up_nudge', 'Drafts a polite nudge when someone has not answered the user''s question for days.', 1, '2026-10-09T00:00:00+00:00');

-- Every suggestion produced: sent, held for quiet hours or for the next brief (#574), answered, or dropped.
-- notification_id is reserved with the row, before anything is sent: a restart finds the note or makes it, once.
CREATE TABLE IF NOT EXISTS proactive_suggestions (
    id              TEXT PRIMARY KEY,
    notification_id TEXT UNIQUE,
    suggestion_type TEXT NOT NULL,
    description     TEXT NOT NULL,
    -- deferred (quiet hours) | held (next brief) | pending | approved | dismissed | expired | replaced | dropped
    status          TEXT NOT NULL,
    confidence      REAL,
    threshold       REAL,
    source          TEXT,
    event_type      TEXT,
    item_id         TEXT,
    payload         TEXT NOT NULL,        -- JSON notification payload
    context         TEXT,                 -- JSON pruned cognitive scratchpad
    task_id         TEXT,
    created_at      TEXT NOT NULL,
    actioned_at     TEXT,
    decision        TEXT,                 -- now | brief | quiet
    reason          TEXT,                 -- why, in plain words (Activity)
    fingerprint     TEXT,                 -- changes only when something real about the item does
    topic           TEXT,                 -- who wrote and about what: another version of a message has the same one
    thread_id       TEXT,                 -- the email conversation
    due_at          TEXT,                 -- when it starts or is due (UTC ISO)
    brief_id        TEXT,                 -- the brief that shows it (reserved before that brief is posted)
    delivered_at    TEXT                  -- when it was sent or shown
);
CREATE INDEX IF NOT EXISTS idx_proactive_suggestions_created ON proactive_suggestions(created_at);
