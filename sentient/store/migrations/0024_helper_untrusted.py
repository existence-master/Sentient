"""A helper remembers whose content it read, so its chat is marked when its report arrives (#666)."""

from __future__ import annotations

from typing import Any


async def migrate(store: Any) -> None:
    await store.ensure_column("subagents", "untrusted", "TEXT")
