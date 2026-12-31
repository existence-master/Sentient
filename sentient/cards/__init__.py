"""Interactive cards in the chat (#190): small pages the assistant writes (``show_card``) and the widgets of MCP Apps.

Neither is trusted. Both run in a frame the window loads from ``GET /cards/frame``: an empty page whose headers give it
an origin of its own and no network, so it can't reach the window, the engine's API or the internet. The window hands
the page to that frame; nothing in the frame's address or answer is private, so it needs no token.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterable
from typing import Any

MAX_CARD_CHARS = 200_000
REPORT_WAIT_S = 8.0
MAX_ERRORS = 3
MAX_ERROR_CHARS = 300
NOT_LOOKED_AT = "The chat isn't open in a window, so nobody checked the card for errors."

# a web host by name: an address on this computer or the home network is never one an app may reach
_DOMAIN = re.compile(r"(https|wss)://(\*\.)?([a-z0-9-]+\.)+[a-z][a-z0-9-]*(:\d{1,5})?", re.I)
_LOCAL = re.compile(r"\.(local|localhost|internal|lan|home|arpa)(:\d+)?$", re.I)

# Waits for the window to hand over the page, once. ``document.open`` keeps the page's headers.
FRAME = """<!doctype html><meta charset="utf-8"><script>
addEventListener('message', function take(e) {
  if (e.source !== parent || !e.data || typeof e.data.sentientPage !== 'string') return;
  removeEventListener('message', take);
  document.open(); document.write(e.data.sentientPage); document.close();
});
parent.postMessage({sentientFrame: 'ready'}, '*');
</script>"""


def domains(values: Any) -> list[str]:
    """The web addresses among ``values`` an app may use, as an app's own word can't be trusted."""
    out = [str(v).strip().rstrip("/").lower() for v in values or [] if isinstance(v, str)] if isinstance(values, Iterable) else []
    return list(dict.fromkeys(v for v in out if _DOMAIN.fullmatch(v) and not _LOCAL.search(v)))[:20]


def frame_headers(connect: list[str], resources: list[str]) -> dict[str, str]:
    connect, resources = domains(connect), [d for d in domains(resources) if d.startswith("https:")]
    more = "".join(f" {d}" for d in resources)
    policy = [
        "sandbox allow-scripts allow-forms", "default-src 'none'", f"script-src 'unsafe-inline'{more}", f"style-src 'unsafe-inline'{more}",
        f"img-src data: blob:{more}", f"font-src data:{more}", f"media-src data: blob:{more}",
        f"connect-src {' '.join(connect) or chr(39) + 'none' + chr(39)}", "form-action 'none'", "base-uri 'none'", "webrtc 'block'",
    ]
    return {"Content-Security-Policy": "; ".join(policy), "X-DNS-Prefetch-Control": "off", "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"}


class CardReports:
    """What the window saw when it ran a card, for the call that waits for it."""

    def __init__(self) -> None:
        self._waiting: dict[str, asyncio.Future] = {}

    async def wait(self, call_id: str, timeout: float = REPORT_WAIT_S) -> list[str] | None:
        """The errors of the card, or None when no window ran it in time."""
        future = self._waiting[call_id] = asyncio.get_running_loop().create_future()
        try:
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            return None
        finally:
            if self._waiting.get(call_id) is future:
                del self._waiting[call_id]

    async def report(self, store: Any, call_id: str, errors: list[str]) -> None:
        """From the window. Errors after the call ended (a button that fails) go into its stored result, where the model
        reads them with the next message."""
        errors = [" ".join(str(e).split())[:MAX_ERROR_CHARS] for e in errors[:MAX_ERRORS]]
        future = self._waiting.get(call_id)
        if future is not None and not future.done():
            future.set_result(errors)
            return
        if not errors:
            return
        row = await store.fetchone(
            "SELECT id, content FROM messages WHERE tool_call_id = ? AND role = 'tool' AND name = 'show_card'"
            " ORDER BY created_at DESC, rowid DESC LIMIT 1", (call_id,),
        )
        try:
            result = json.loads(row["content"] or "") if row is not None else None
        except ValueError:
            return
        if isinstance(result, dict) and result.get("shown"):
            result["errors_when_used"] = errors
            await store.execute("UPDATE messages SET content = ? WHERE id = ?", (json.dumps(result, ensure_ascii=False), row["id"]))
