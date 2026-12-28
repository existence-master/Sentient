"""When the chosen search provider fails: DuckDuckGo steps in and says so, and the API key never shows up anywhere."""

from __future__ import annotations

import logging

import httpx
import pytest
import respx

from sentient.integrations.plugins import search

KEY = "AIza-secret-key"
ROWS = [{"title": "T", "url": "https://example.org", "snippet": "s"}]


@pytest.fixture
def ddg(monkeypatch):
    asked = []

    async def fake(query, n):
        asked.append(query)
        return ROWS

    monkeypatch.setattr(search, "ddg_search", fake)
    return asked


async def _connect(app, plugin, creds):
    async def connected(pid):
        return pid == plugin

    async def credentials(pid):
        return creds

    app.integrations.is_connected = connected
    app.integrations.get_credentials = credentials


@pytest.mark.parametrize("answer", [
    httpx.Response(403, json={"error": "gone"}), httpx.Response(200, text="<html>moved</html>"),
    httpx.Response(200, json=[]), httpx.Response(200, json={"items": [1]}),
    httpx.ConnectError("no route"),
], ids=["error status", "not json", "a list", "odd items", "unreachable"])
async def test_google_failing_uses_duckduckgo_and_never_shows_the_key(app, ctx, ddg, caplog, answer):
    app.config.integrations.search_provider = "google_cse"
    await _connect(app, "google_cse", {"api_key": KEY, "cx": "cx"})
    with respx.mock() as router, caplog.at_level(logging.DEBUG, logger="sentient"):
        route = router.get(url__startswith=search.GOOGLE_CSE_URL)
        route.mock(side_effect=answer) if isinstance(answer, Exception) else route.mock(return_value=answer)
        res = await app.registry.get("web_search").call(ctx, {"query": "Pune monsoon"})
    assert res["provider"] == "duckduckgo" and res["results"] == ROWS and ddg == ["Pune monsoon"]
    assert "January 1, 2027" in res["note"] and res["note"].endswith("Used DuckDuckGo instead.")
    assert KEY not in str(res) and KEY not in caplog.text


async def test_the_free_you_com_limit_uses_duckduckgo(app, ctx, ddg):
    app.config.integrations.search_provider = "youcom"
    with respx.mock() as router:
        router.get(url__startswith="https://api.you.com/").mock(return_value=httpx.Response(429))
        res = await app.registry.get("web_search").call(ctx, {"query": "x"})
    assert res["provider"] == "duckduckgo" and "free search limit is used up" in res["note"]


async def test_your_own_searxng_is_never_replaced(app, ctx, ddg):
    app.config.integrations.search_provider = "searxng"
    app.config.integrations.searxng_url = "https://search.example.com"
    with respx.mock() as router:
        router.get(url__startswith="https://search.example.com").mock(return_value=httpx.Response(502))
        res = await app.registry.get("web_search").call(ctx, {"query": "private question"})
    assert ddg == [] and "SearXNG server answered with an error (502)" in res["error"]


async def test_searxng_without_an_address_asks_for_it(app, ctx, ddg):
    app.config.integrations.search_provider = "searxng"
    app.config.integrations.searxng_url = ""
    res = await app.registry.get("web_search").call(ctx, {"query": "private question"})
    assert ddg == [] and "Add your SearXNG address" in res["error"]


async def test_when_the_fallback_fails_too_the_first_reason_stays(app, ctx, monkeypatch):
    async def down(query, n):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(search, "ddg_search", down)
    app.config.integrations.search_provider = "google_cse"
    await _connect(app, "google_cse", {"api_key": KEY, "cx": "cx"})
    with respx.mock() as router:
        router.get(url__startswith=search.GOOGLE_CSE_URL).mock(return_value=httpx.Response(403))
        res = await app.registry.get("web_search").call(ctx, {"query": "x"})
    assert "January 1, 2027" in res["error"] and "DuckDuckGo didn't answer either" in res["error"]
    assert "Used DuckDuckGo" not in res["error"] and KEY not in str(res)
