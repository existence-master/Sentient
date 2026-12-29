"""Suggestions remember when they were told and why (#574): now, kept for the next brief, or not at all."""

from __future__ import annotations

from typing import Any


async def migrate(store: Any) -> None:
    for column in ("decision", "reason", "fingerprint", "topic", "thread_id", "due_at", "brief_id", "delivered_at"):
        await store.ensure_column("proactive_suggestions", column, "TEXT")
