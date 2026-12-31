"""A meeting remembers the device that recorded it, such as smart glasses (#171)."""

from __future__ import annotations

from typing import Any


async def migrate(store: Any) -> None:
    await store.ensure_column("meetings", "device", "TEXT")
