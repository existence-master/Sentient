"""Sites the user signed in to in Sentient's browser (#111), for "Sign out" in Settings > Browser.

Only names are kept (the site, its addresses, when): the sign-in itself stays in the browser profile.
"""

from __future__ import annotations

import ipaddress
import json
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

META_KEY = "browser.signins"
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

    async def list(self, profiles: Any) -> list[dict]:
        data = await self._load()
        return [{"profile": p, "site": s, "at": e.get("at")} for p in profiles for s, e in sorted(data.get(p, {}).items())]

    async def origins(self, profile: str, site: str) -> list[str]:
        seen = (await self._load()).get(profile, {}).get(site, {}).get("origins") or []
        www = f"https://www.{site}"
        return sorted({*seen, f"https://{site}", *([www] if site_of(www) == site else [])})

    async def remove(self, profile: str, site: str | None = None) -> None:
        data = await self._load()
        if site is None:
            data.pop(profile, None)
        else:
            data.get(profile, {}).pop(site, None)
        await self._save(data)

    async def rename(self, old: str, new: str) -> None:
        data = await self._load()
        if old in data:
            data[new] = data.pop(old)
            await self._save(data)
