"""A memory remembers how many different questions it came up for (#181)."""

from __future__ import annotations

from typing import Any


async def migrate(store: Any) -> None:
    await store.ensure_column("facts", "recall_keys", "TEXT NOT NULL DEFAULT '[]'")
