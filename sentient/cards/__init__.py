"""Interactive cards in the chat (#190): small pages the assistant writes (``show_card``) and the widgets of MCP Apps.

Neither is trusted. Both run in a frame the window loads from ``GET /cards/frame``: an empty page whose headers give it
an origin of its own and no network, so it can't reach the window, the engine's API or the internet. The window hands
the page to that frame; nothing in the frame's address or answer is private, so it needs no token.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
from collections.abc import Iterable
from typing import Any
from urllib.parse import urlsplit

MAX_CARD_CHARS = 200_000
REPORT_WAIT_S = 8.0
MAX_ERRORS = 3
MAX_ERROR_CHARS = 300
EARLY_S = 0.5  # how long a report waits for its call to start waiting, before it counts as one that came later
LATE_S = 30.0  # a card's error can come before its result is stored: other calls of the same step still run
NOT_LOOKED_AT = "No window ran the card in time, so nobody checked it for errors."

# a web host by name: an address on this computer or the home network is never one an app may reach
_DOMAIN = re.compile(r"(https|wss)://(\*\.)?([a-z0-9-]+\.)+[a-z][a-z0-9-]*(:\d{1,5})?", re.I)
_LOCAL = re.compile(r"\.(local|localhost|internal|lan|home|arpa)(:\d+)?$", re.I)

# Waits for the window to hand over the page, once. ``document.open`` keeps the page's headers. A page that goes to another
# address is stopped and leaves an empty frame, so the window asks now and then whether this one is still here.
# These listeners come first, so that no listener of the page can keep the question from them.
FRAME = """<!doctype html><meta charset="utf-8"><script>
addEventListener('message', function take(e) {
  if (e.source !== parent || !e.data || typeof e.data.sentientPage !== 'string') return;
  removeEventListener('message', take);
  document.open();
  addEventListener('message', (e) => {
    if (e.source !== parent || !e.data || !e.data.sentientPing) return;
    e.stopImmediatePropagation();
    parent.postMessage({sentientFrame: 'here'}, '*');
  }, true);
  addEventListener('beforeunload', () => parent.postMessage({sentientFrame: 'leaving'}, '*'));
  document.write(e.data.sentientPage); document.close();
});
parent.postMessage({sentientFrame: 'ready'}, '*');
</script>"""


def domains(values: Any) -> list[str]:
    """The web addresses among ``values`` an app may use, as an app's own word can't be trusted."""
    out = [str(v).strip().rstrip("/").lower() for v in values or [] if isinstance(v, str)] if isinstance(values, Iterable) else []
    return list(dict.fromkeys(v for v in out if _DOMAIN.fullmatch(v) and not _LOCAL.search(v)))[:20]


async def _ips(host: str) -> list[str]:
    """Where a name leads now; nothing when it can't be found."""
    try:
        found = await asyncio.wait_for(asyncio.get_running_loop().getaddrinfo(host, None), 3)
    except (OSError, UnicodeError, TimeoutError):
        return []
    return [str(i[4][0]) for i in found]


async def on_the_web(values: Any) -> list[str]:
    """:func:`domains` without the names that lead to this computer or the home network, or nowhere. ``*.example.com``
    stays: there is no one name to look up."""
    async def public(address: str) -> bool:
        host = urlsplit(address).hostname or ""
        ips = [] if host.startswith("*.") else await _ips(host)
        return host.startswith("*.") or (bool(ips) and all(ipaddress.ip_address(ip.split("%")[0]).is_global for ip in ips))

    kept = domains(values)
    return [v for v, ok in zip(kept, await asyncio.gather(*map(public, kept)), strict=True) if ok]


def frame_headers(connect: list[str], resources: list[str]) -> dict[str, str]:
    connect, resources = domains(connect), [d for d in domains(resources) if d.startswith("https:")]
    more = "".join(f" {d}" for d in resources)
    policy = [
        "sandbox allow-scripts allow-forms", "default-src 'none'", f"script-src 'unsafe-inline'{more}", f"style-src 'unsafe-inline'{more}",
        f"img-src data: blob:{more}", f"font-src data:{more}", f"media-src data: blob:{more}",
        f"connect-src {' '.join(connect) or chr(39) + 'none' + chr(39)}", "form-action 'none'", "base-uri 'none'",
    ]
    # Chromium has no CSP for WebRTC, which can send data anywhere. This header stops it, and every other connection but
    # these, a second time. It reads a WebSocket's address as https.
    allowed = " ".join(f'"{d}/*"' for d in dict.fromkeys(re.sub("^wss:", "https:", d) for d in [*connect, *resources]))
    return {"Content-Security-Policy": "; ".join(policy), "Connection-Allowlist": f"({allowed})", "X-DNS-Prefetch-Control": "off", "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"}


class CardReports:
    """What the window saw when it ran a card, for the call that waits for it."""

    def __init__(self) -> None:
        self._waiting: dict[tuple[str, str], asyncio.Future] = {}  # (chat, call): a model may use a call id twice
        self._early: list[dict] = []  # a card the user just approved can run before its call does

    async def wait(self, session_id: str, call_id: str, timeout: float = REPORT_WAIT_S) -> list[str] | None:
        """The errors of the card, or None when no window ran it in time."""
        early = next((e for e in self._early if e["call"] == call_id and e["chat"] in (None, session_id) and not e["taken"]), None)
        if early is not None:
            early["taken"] = True
            return early["errors"]
        key = (session_id, call_id)
        future = self._waiting[key] = asyncio.get_running_loop().create_future()
        try:
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            return None
        finally:
            if self._waiting.get(key) is future:
                del self._waiting[key]

    async def report(self, store: Any, session_id: str | None, call_id: str, errors: list[str]) -> None:
        """From the window (a new chat's window may not know its id yet: then the call's id decides). Errors after the
        call ended (a button that fails) go into its stored result, where the model reads them with the next message."""
        errors = [" ".join(str(e).split())[:MAX_ERROR_CHARS] for e in errors[:MAX_ERRORS]]
        future = next((f for (sid, cid), f in self._waiting.items()
                       if cid == call_id and session_id in (None, sid) and not f.done()), None)
        if future is not None:
            future.set_result(errors)
            return
        row = await self._stored(store, session_id, call_id) if session_id else None  # at once, for the next message
        if row is None:
            early = {"chat": session_id, "call": call_id, "errors": errors, "taken": False}
            self._early.append(early)
            try:
                await asyncio.sleep(EARLY_S)
                until = asyncio.get_running_loop().time() + LATE_S
                while not early["taken"] and (row := await self._stored(store, session_id, call_id)) is None:
                    if asyncio.get_running_loop().time() > until:
                        return
                    await asyncio.sleep(0.25)
            finally:
                self._early.remove(early)
            if early["taken"]:
                return
        if not errors:
            return
        try:
            result = json.loads(row["content"] or "")
        except ValueError:
            return
        if isinstance(result, dict) and result.get("shown"):
            result["errors_when_used"] = errors
            await store.set_message_content(int(row["rowid"]), json.dumps(result, ensure_ascii=False))

    @staticmethod
    async def _stored(store: Any, session_id: str | None, call_id: str) -> Any:
        return await store.fetchone(
            "SELECT rowid, content FROM messages WHERE tool_call_id = ? AND role = 'tool' AND name = 'show_card'"
            " AND (? IS NULL OR session_id = ?) ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (call_id, session_id, session_id),
        )
