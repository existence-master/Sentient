"""Sites the user signed in to in Sentient's browser (#111), for "Sign out" in Settings > Browser.

Only names are kept (the site, its addresses, when): the sign-in itself stays in the browser profile. A website can store
a sign-in under any of its addresses (app.shop.com and shop.com), and the browser can't list which ones did, so every
address the browser showed is remembered for "Sign out" to clear.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

META_KEY = "browser.signins"
ORIGINS_KEY = "browser.origins"
_SECOND_LEVEL = {"ac", "co", "com", "edu", "gov", "govt", "ne", "net", "nic", "or", "org", "res"}  # co.uk, com.au, gov.in


def site_of(url: str) -> str:
    """The site an address belongs to: ``https://login.shop.co.uk/a`` is ``shop.co.uk``. "" for anything not a website."""
    parts = urlsplit(str(url or ""))
    host = (parts.hostname or "").lower().rstrip(".")
    if parts.scheme not in ("http", "https") or not host:
        return ""
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        labels = host.split(".")
    keep = 3 if len(labels) > 2 and len(labels[-1]) == 2 and labels[-2] in _SECOND_LEVEL else 2
    return ".".join(labels[-keep:])


def covers(site: str, cookie_domain: str) -> bool:
    """True when a cookie of this domain belongs to the site."""
    return site_of(f"http://{cookie_domain.lstrip('.')}/") == site


class SignIns:
    def __init__(self, app: Any):
        self.app = app
        self._visited: dict[str, set[str]] = {}  # profile -> addresses shown, also in a frame
        self._read = False
        self._saving = asyncio.Lock()

    async def _load(self) -> dict[str, dict[str, dict]]:
        store = getattr(self.app, "store", None)
        raw = await store.get_meta(META_KEY) if store is not None else None
        try:
            data = json.loads(raw or "{}")
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    async def _save(self, data: dict) -> None:
        store = getattr(self.app, "store", None)
        if store is not None:
            await store.set_meta(META_KEY, json.dumps(data))

    async def add(self, profile: str, sites: dict[str, set[str]]) -> None:
        data = await self._load()
        known = data.setdefault(profile, {})
        before = json.dumps(known, sort_keys=True)
        for site, origins in sites.items():
            entry = known.setdefault(site, {"at": datetime.now(UTC).isoformat(), "origins": []})
            entry["origins"] = sorted({*entry["origins"], *origins})
        if json.dumps(known, sort_keys=True) != before:
            await self._save(data)

    def visited(self, profile: str, url: str) -> bool:
        """Remember the address of a page that was shown. True when it is new and has to be saved."""
        if not site_of(url):
            return False
        parts = urlsplit(url)
        known = self._visited.setdefault(profile, set())
        origin = f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}"
        if origin in known:
            return False
        known.add(origin)
        return True

    async def _read_visited(self) -> None:
        store = getattr(self.app, "store", None)
        if self._read or store is None:
            return
        try:
            saved = json.loads(await store.get_meta(ORIGINS_KEY) or "{}")
        except ValueError:
            saved = {}
        for profile, origins in saved.items():
            self._visited.setdefault(profile, set()).update(origins)
        self._read = True

    async def save_visited(self) -> None:
        async with self._saving:
            await self._read_visited()
            store = getattr(self.app, "store", None)
            if store is not None:
                await store.set_meta(ORIGINS_KEY, json.dumps({p: sorted(o) for p, o in sorted(self._visited.items()) if o}))

    async def list(self, profiles: Any) -> list[dict]:
        data = await self._load()
        return [{"profile": p, "site": s, "at": e.get("at")} for p in profiles for s, e in sorted(data.get(p, {}).items())]

    async def origins(self, profile: str, site: str, hosts: Iterable[str] = ()) -> list[str]:
        """Every address of the site that can hold something in this profile. ``hosts``: the ones its cookies name."""
        async with self._saving:
            await self._read_visited()
        seen = (await self._load()).get(profile, {}).get(site, {}).get("origins") or []
        www = f"https://www.{site}"
        shown = [o for o in self._visited.get(profile, ()) if site_of(o) == site]
        return sorted({*seen, *shown, *(f"https://{h}" for h in hosts), f"https://{site}", *([www] if site_of(www) == site else [])})

    async def remove(self, profile: str, site: str | None = None) -> None:
        data = await self._load()
        if site is None:
            data.pop(profile, None)
        else:
            data.get(profile, {}).pop(site, None)
        await self._save(data)
        async with self._saving:
            await self._read_visited()
        kept = self._visited.pop(profile, set())
        if site is not None:
            self._visited[profile] = {o for o in kept if site_of(o) != site}
        await self.save_visited()

    async def rename(self, old: str, new: str) -> None:
        data = await self._load()
        if old in data:
            data[new] = data.pop(old)
            await self._save(data)
        async with self._saving:
            await self._read_visited()
        self._visited[new] = self._visited.pop(old, set())
        await self.save_visited()
