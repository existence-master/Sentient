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
        return "duckduckgo", ROWS

    monkeypatch.setattr(search, "keyless_search", fake)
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


@pytest.fixture
def engines(monkeypatch):
    """What each keyless engine answers: rows, or what it raises. Without an answer: nothing found."""
    import ddgs
    from ddgs.engines import ENGINES

    for engine in search.KEYLESS:  # ddgs switches engines off and on between versions
        monkeypatch.setitem(ENGINES["text"], engine, object)
    answers, asked = {}, []

    class FakeDDGS:
        def text(self, query, *, backend, **_):
            asked.append(backend)
            got = answers.get(backend, RuntimeError("No results found."))
            if isinstance(got, Exception):
                raise got
            return got

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    return answers, asked


HIT = [{"title": "T", "href": "https://example.org", "body": "s"}]


async def test_others_are_asked_one_at_a_time_and_named(app, ctx, engines):
    answers, asked = engines
    answers |= {"brave": RuntimeError("DNSError: secret words"), "mojeek": [{"title": "Ad", "href": "/go/v1/x", "body": ""}], "startpage": HIT}
    res = await app.registry.get("web_search").call(ctx, {"query": "secret words"})
    assert asked == ["duckduckgo", "brave", "mojeek", "startpage"]
    assert res["provider"] == "startpage" and res["results"] == ROWS
    assert res["note"] == "DuckDuckGo had no answer, so this is from Startpage."


async def test_an_engine_the_library_switched_off_is_left_out(app, ctx, engines, monkeypatch):
    """ddgs takes an engine it doesn't have as "choose yourself", and would ask ones we never named."""
    from ddgs.engines import ENGINES

    monkeypatch.delitem(ENGINES["text"], "mojeek")
    await app.registry.get("web_search").call(ctx, {"query": "x"})
    assert engines[1] == ["duckduckgo", "brave", "startpage"]


async def test_nobody_found_anything(app, ctx, engines):
    res = await app.registry.get("web_search").call(ctx, {"query": "x"})
    assert engines[1] == list(search.KEYLESS) and res["results"] == [] and "limiting this computer" in res["note"]


async def test_no_engine_can_be_reached(app, ctx, engines):
    engines[0].update({e: RuntimeError("DNSError: https://html.duckduckgo.com/html/?q=secret") for e in search.KEYLESS})
    res = await app.registry.get("web_search").call(ctx, {"query": "secret"})
    assert res["error"].startswith("The web search didn't answer.") and "secret" not in res["error"]
