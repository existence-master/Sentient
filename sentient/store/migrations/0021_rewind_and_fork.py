"""Rewinding and forking a chat (#188): where a chat's set-aside turns came from, and which messages are copies."""

from __future__ import annotations

from typing import Any


async def migrate(store: Any) -> None:
    await store.ensure_column("sessions", "rewound_from", "TEXT")
    await store.ensure_column("messages", "copied_from", "TEXT")
