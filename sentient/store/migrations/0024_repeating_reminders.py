"""A reminder or an alarm can repeat, and knows whether its words came from outside content (#706)."""

from __future__ import annotations

from typing import Any


async def migrate(store: Any) -> None:
    await store.ensure_column("reminders", "repeat", "TEXT")
    await store.ensure_column("reminders", "outside", "TEXT NOT NULL DEFAULT ''")
    if await store.columns("reminders"):
        # nobody noted it until now: one the model set may hold words from an email or a page, so it stays marked
        await store.db.execute("UPDATE reminders SET outside = 'an earlier chat' WHERE source = 'chat' AND outside = ''")
