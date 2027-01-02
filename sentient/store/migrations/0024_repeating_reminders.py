"""A reminder or an alarm can repeat (#706)."""

from __future__ import annotations

from typing import Any


async def migrate(store: Any) -> None:
    await store.ensure_column("reminders", "repeat", "TEXT")
