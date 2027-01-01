"""A memory about one event knows until when it is something to act on (#651)."""

from __future__ import annotations

from typing import Any


async def migrate(store: Any) -> None:
    await store.ensure_column("facts", "act_until", "TEXT")
