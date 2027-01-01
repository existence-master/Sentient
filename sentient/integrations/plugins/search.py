"""Internet search. Keyless default: DuckDuckGo, then a few others when it has no answer (ddgs). Alternatives: You.com (keyless or keyed), Brave, Google CSE,
SearXNG."""

from __future__ import annotations

import asyncio
import logging

import httpx

from sentient.integrations.base import IntegrationError, IntegrationPlugin, itool, manager_from
from sentient.integrations.common import http_client
from sentient.tools.base import ToolContext

log = logging.getLogger(__name__)

GOOGLE_CSE_URL = "https://www.googleapis.com/customsearch/v1"


def google_cse_url(base_url: str, params: dict) -> httpx.URL:
    """The address to call with the search parameters added to any it already has (httpx's ``params=`` would
    replace a query such as ``?tenant=abc`` in a custom address)."""
    return httpx.URL(base_url or GOOGLE_CSE_URL).copy_merge_params(params)


# Who a search without a key goes to: the next one only when those before it had no answer (#656). Named here because
# ddgs asks up to eleven when it may choose. docs/PRIVACY.md lists the same names.
KEYLESS = {"duckduckgo": "DuckDuckGo", "brave": "Brave", "mojeek": "Mojeek", "startpage": "Startpage"}


def _keyless_sync(query: str, n: int, region: str) -> tuple[str, list[dict]]:
    from ddgs import DDGS
    from ddgs.engines import ENGINES

    reached = False
    for engine in KEYLESS:
        if engine not in ENGINES["text"]:  # switched off in this version: asked for it, ddgs would choose by itself
            continue
        try:
            found = DDGS().text(query, region=region, safesearch="moderate", max_results=n, backend=engine) or []
        except Exception as exc:  # ddgs raises when nothing is found too
            reached = reached or "no results" in str(exc).lower()
            log.info("search with %s gave nothing: %s", engine, type(exc).__name__)
            continue
        reached = True
        rows = [{"title": r.get("title"), "url": r.get("href") or r.get("url"), "snippet": r.get("body")} for r in found]
        rows = [r for r in rows if str(r["url"]).startswith(("http://", "https://"))]  # an engine's own pages have short links
        if rows:
            return engine, rows
    if not reached:
        raise IntegrationError("The web search didn't answer. Check the internet connection, or try again in a minute.")
    return "duckduckgo", []


async def keyless_search(query: str, n: int, region: str = "wt-wt") -> tuple[str, list[dict]]:
    """``(who answered, results)``."""
    return await asyncio.to_thread(_keyless_sync, query, n, region)


async def brave_search(key: str, query: str, n: int) -> list[dict]:
    async with http_client(headers={"X-Subscription-Token": key, "Accept": "application/json"}) as http:
        r = await http.get("https://api.search.brave.com/res/v1/web/search", params={"q": query, "count": min(n, 20)})
    r.raise_for_status()
    rows = (r.json().get("web") or {}).get("results") or []
    return [{"title": x.get("title"), "url": x.get("url"), "snippet": x.get("description")} for x in rows]


async def google_cse_search(key: str, cx: str, query: str, n: int, base_url: str = "") -> list[dict]:
    async with http_client() as http:
        # never followed: a redirect would take the key along, maybe to an address without https
        r = await http.get(google_cse_url(base_url, {"key": key, "cx": cx, "q": query, "num": min(n, 10)}),
                           follow_redirects=False)
    r.raise_for_status()
    rows = r.json().get("items") or []
    return [{"title": x.get("title"), "url": x.get("link"), "snippet": x.get("snippet")} for x in rows]


YOUCOM_USER_AGENT = "youdotcom-integration/existence-master-Sentient"


async def youcom_search(key: str | None, query: str, n: int) -> list[dict]:
    """You.com web search. No key: the free keyless endpoint (about 100 searches a day). With a key: the API."""
    headers = {"User-Agent": YOUCOM_USER_AGENT, "Accept": "application/json"}
    async with http_client(headers={**headers, "X-API-Key": key} if key else headers) as http:
        if key:
            r = await http.post("https://ydc-index.io/v1/search", json={"query": query, "count": min(n, 100)})
        else:
            r = await http.get("https://api.you.com/v1/agents/search", params={"query": query, "count": min(n, 50)})
    if r.status_code in (401, 403) and key:
        raise IntegrationError("You.com didn't accept the API key. Reconnect You.com in Integrations.")
    if r.status_code in (402, 429) and not key:
        raise IntegrationError("You.com's free search limit is used up for today. Connect a You.com API key for more.")
    r.raise_for_status()
    data = r.json().get("results") or {}
    rows = list(data.get("web") or []) + list(data.get("news") or [])
    return [{"title": x.get("title"), "url": x.get("url"),
             "snippet": " ".join((x.get("snippets") or [])[:2]) or x.get("description")} for x in rows[:n]]


async def searxng_search(base: str, query: str, n: int) -> list[dict]:
    async with http_client() as http:
        r = await http.get(base.rstrip("/") + "/search", params={"q": query, "format": "json"})
    r.raise_for_status()
    rows = r.json().get("results") or []
    return [{"title": x.get("title"), "url": x.get("url"), "snippet": x.get("content")} for x in rows[:n]]


PROVIDER_NAMES = {"brave": "Brave Search", "google_cse": "Google Custom Search", "youcom": "You.com",
                  "searxng": "your SearXNG server"}


def _failure(provider: str, exc: Exception) -> str:
    """Why the chosen provider gave no results, in a plain sentence. Never the exception's own text: httpx puts the
    whole address in it, and Google's has the API key in the query."""
    if isinstance(exc, IntegrationError):
        return str(exc)
    status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
    log.warning("web search with %s failed: %s", provider, status or type(exc).__name__)
    name = PROVIDER_NAMES[provider]
    said = f"{name[0].upper()}{name[1:]} " + (f"answered with an error ({status})." if status else "didn't answer.")
    if provider == "google_cse":
        said += " Google ended this search service on January 1, 2027; pick another one in Settings > Integrations."
    return said


@itool("internet_search", "web_search")
async def web_search(ctx: ToolContext, query: str, max_results: int = 8) -> dict:
    """Search the internet for current, factual information (news, facts, prices, people, places, how-tos).
    Returns titles, URLs and snippets. Use web_fetch on a result URL to read the full page."""
    mgr = manager_from(ctx)
    cfg = mgr.app.config.integrations
    n = max(1, min(int(max_results or 8), 20))
    provider = cfg.search_provider
    note = None
    results: list[dict] | None = None
    try:
        if provider == "brave":
            c = await mgr.get_credentials("brave_search") if await mgr.is_connected("brave_search") else None
            if c and c.get("api_key"):
                results = await brave_search(c["api_key"], query, n)
            else:
                note = "Brave Search isn't connected."
        elif provider == "google_cse":
            c = await mgr.get_credentials("google_cse") if await mgr.is_connected("google_cse") else None
            if c and c.get("api_key") and c.get("cx"):
                results = await google_cse_search(c["api_key"], c["cx"], query, n, c.get("base_url", ""))
            else:
                note = "Google Custom Search isn't connected."
        elif provider == "youcom":
            c = await mgr.get_credentials("youcom") if await mgr.is_connected("youcom") else None
            results = await youcom_search((c or {}).get("api_key") or None, query, n)
        elif provider == "searxng":
            if cfg.searxng_url:
                results = await searxng_search(cfg.searxng_url, query, n)
            else:
                note = "No SearXNG URL is set."
    except (httpx.HTTPError, IntegrationError, ValueError, AttributeError, TypeError, KeyError) as exc:
        # the last four: an answer that isn't JSON, or not in the shape we expect
        note = _failure(provider, exc)
        if provider == "searxng":  # someone who runs their own search didn't agree to send it anywhere else
            raise IntegrationError(note) from None
    if keyless := results is None:
        provider, results = await keyless_search(query, n)
        if note:
            note += f" Used {KEYLESS[provider]} instead."
        elif provider != "duckduckgo":
            note = f"DuckDuckGo had no answer, so this is from {KEYLESS[provider]}."
    out: dict = {"query": query, "provider": provider, "results": results}
    if note:
        out["note"] = note
    if not results:
        out["note"] = (note + " " if note else "") + "No results found. Try different words." + (
            # they answer the same way when one computer searched a lot
            " If nothing at all comes up, the search engines may be limiting this computer: try again in a few minutes."
            if keyless else "")
    return out


class SearchPlugin(IntegrationPlugin):
    id = "internet_search"
    display_name = "Internet Search"
    description = (
        "Searches the web for real-time, factual information on any topic. Works out of the box with "
        "DuckDuckGo (or Brave, Mojeek or Startpage when it has no answer) and needs no account or key. You can switch to You.com (also works without a key), Brave "
        "Search, Google Custom Search or your own SearXNG server in Settings."
    )
    category = "knowledge"
    icon = "search"
    auth_type = "builtin"
    selection_hint = "Use to search the internet for current information, facts, prices, events or anything you don't know."
    tools = [web_search]


PLUGIN = SearchPlugin()
