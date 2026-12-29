"""A subagent stopped by a restart can carry on: its transcript, what it needs to continue, and its task run (#577)."""

from __future__ import annotations

from typing import Any


async def migrate(store: Any) -> None:
    for column in ("run_id", "messages", "state"):
        await store.ensure_column("subagents", column, "TEXT")
