-- Meetings the user recorded (#160). Idempotent. The audio is never written anywhere: only its text is kept.

CREATE TABLE IF NOT EXISTS meetings (
    id           TEXT PRIMARY KEY,
    title        TEXT NOT NULL DEFAULT '',
    named        INTEGER NOT NULL DEFAULT 0,         -- 1 once the user named it: the summary keeps that title
    status       TEXT NOT NULL,                      -- recording | transcribing | summarizing | ready | stopped
    started_at   TEXT NOT NULL,
    ended_at     TEXT,
    others       INTEGER NOT NULL DEFAULT 1,         -- 0: only the microphone was recorded
    device       TEXT,                               -- the paired device that recorded it (#171); NULL: this computer
    summary      TEXT NOT NULL DEFAULT '',
    decisions    TEXT NOT NULL DEFAULT '[]',         -- JSON list of sentences
    actions      TEXT NOT NULL DEFAULT '[]',         -- JSON list of {what, who, due, task_id}
    missed_ms    INTEGER NOT NULL DEFAULT 0,         -- speech that could not be turned into text
    error        TEXT                                -- plain sentence, or NULL
);

CREATE TABLE IF NOT EXISTS meeting_lines (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id  TEXT NOT NULL,
    track       TEXT NOT NULL,                       -- you (the microphone) | others (the computer's sound)
    at_ms       INTEGER NOT NULL,                    -- from the start of the meeting
    end_ms      INTEGER NOT NULL,
    text        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_meeting_lines ON meeting_lines(meeting_id, at_ms);
