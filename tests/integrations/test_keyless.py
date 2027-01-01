from __future__ import annotations

import httpx
import respx

from sentient import paths
from sentient.agent.loop import LoopResult
from sentient.integrations.plugins import news as news_mod
from sentient.integrations.plugins import weather as weather_mod
from sentient.integrations.plugins import web as web_mod
from sentient.tasks.scripts import ITEM_KEYS, RESULT_KEYS

RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:media="http://search.yahoo.com/mrss/"><channel>
<title>Top stories - Google News</title>
<item><title>Monsoon brings heavy rain to Pune - The Times of India</title>
<link>https://news.google.com/rss/articles/abc</link><pubDate>Tue, 15 Sep 2026 06:00:00 GMT</pubDate>
<description>&lt;a href="x"&gt;Monsoon brings heavy rain&lt;/a&gt;</description>
<source url="https://timesofindia.indiatimes.com">The Times of India</source></item>
<item><title>Markets rally on rate cut hopes - Mint</title>
<link>https://news.google.com/rss/articles/def</link><pubDate>Tue, 15 Sep 2026 05:00:00 GMT</pubDate>
<source url="https://www.livemint.com">Mint</source></item>
</channel></rss>"""


async def test_duckduckgo_search(app, ctx, monkeypatch):
    import ddgs

    seen = {}

    class FakeDDGS:
        def text(self, query, region, safesearch, max_results, backend):
            assert backend == "duckduckgo"  # and nobody else, when it answers
            seen.update(query=query, max_results=max_results)
            return [{"title": "Pune monsoon", "href": "https://example.org/pune", "body": "Rain update"}]

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    res = await app.registry.get("web_search").call(ctx, {"query": "Pune monsoon 2026", "max_results": 3})
    assert res["provider"] == "duckduckgo"
    assert res["results"] == [{"title": "Pune monsoon", "url": "https://example.org/pune", "snippet": "Rain update"}]
    assert seen == {"query": "Pune monsoon 2026", "max_results": 3}
    assert set(res) <= set(RESULT_KEYS["web_search"])  # the shapes check scripts are held to (#366)
    assert set(res["results"][0]) == set(ITEM_KEYS[("web_search", "results")])


async def test_keyed_search_provider_falls_back(app, ctx, monkeypatch):
    import ddgs

    class FakeDDGS:
        def text(self, *a, **k):
            return []

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    app.config.integrations.search_provider = "brave"
    res = await app.registry.get("web_search").call(ctx, {"query": "x"})
    assert res["provider"] == "duckduckgo" and "Brave Search isn't connected" in res["note"]


async def test_open_meteo_weather(app, ctx):
    app.config.assistant.location = "Pune, India"
    geo = {"results": [
        {"name": "Pune", "latitude": 1.0, "longitude": 2.0, "country": "Somewhere", "admin1": "X", "population": 10},
        {"name": "Pune", "latitude": 18.52, "longitude": 73.86, "country": "India", "country_code": "IN",
         "admin1": "Maharashtra", "population": 3000000, "timezone": "Asia/Kolkata"},
    ]}
    forecast = {"timezone": "Asia/Kolkata",
                "current": {"time": "2026-09-15T12:00", "temperature_2m": 26.5, "apparent_temperature": 29.0,
                            "relative_humidity_2m": 88, "precipitation": 1.2, "weather_code": 63,
                            "wind_speed_10m": 14.0, "is_day": 1},
                "daily": {"time": ["2026-09-15", "2026-09-16"], "weather_code": [63, 3],
                          "temperature_2m_max": [28.0, 29.0], "temperature_2m_min": [22.0, 23.0],
                          "precipitation_probability_max": [90, 40], "precipitation_sum": [12.0, 1.0],
                          "sunrise": ["06:20", "06:20"], "sunset": ["18:35", "18:34"]}}
    with respx.mock() as router:
        router.get("https://nominatim.openstreetmap.org/search").mock(side_effect=httpx.ConnectTimeout("down"))
        g = router.get("https://geocoding-api.open-meteo.com/v1/search").mock(return_value=httpx.Response(200, json=geo))
        f = router.get("https://api.open-meteo.com/v1/forecast").mock(return_value=httpx.Response(200, json=forecast))
        res = await app.registry.get("weather_current").call(ctx, {})
        assert g.calls.last.request.url.params["name"] == "Pune"
        assert f.calls.last.request.url.params["latitude"] == "18.52"
        week = await app.registry.get("weather_forecast").call(ctx, {"location": "Pune, India", "days": 2})
    assert res["location"] == "Pune, Maharashtra, India" and res["provider"] == "open-meteo"
    assert res["current"]["condition"] == "Rain" and res["current"]["temperature_c"] == 26.5
    assert res["today"]["rain_chance_percent"] == 90
    assert [d["condition"] for d in week["forecast"]] == ["Rain", "Overcast"]


async def test_weather_for_a_region(app, ctx, monkeypatch):
    """Goa is a state: Open-Meteo's own search knows only towns and gives Genoa (#692)."""
    monkeypatch.setattr(weather_mod, "_places", {})

    def found(name: str, kind: str, lat: str, **address: str) -> list[dict]:
        return [{"name": name, "addresstype": kind, "lat": lat, "lon": "1.0", "address": address}]

    osm = {"Goa": found("Goa", "state", "15.3", state="Goa", country="India", country_code="in"),
           "Panaji": found("Panaji", "city", "15.49", city="Panaji", state="Goa", country="India", country_code="in"),
           "Singapore": found("Singapore", "country", "1.1", country="Singapore", country_code="sg"), "Smallville": []}
    towns = {
        "Goa": [{"name": "Genoa", "latitude": 44.4, "longitude": 8.9, "country": "Italy", "country_code": "IT",
                 "feature_code": "PPLA", "population": 580097},
                {"name": "Goa", "latitude": 13.7, "longitude": 123.5, "country": "Philippines", "country_code": "PH",
                 "feature_code": "PPLC"}],
        "Singapore": [{"name": "Singapore", "latitude": 1.29, "longitude": 103.85, "country": "Singapore", "country_code": "SG",
                       "feature_code": "PPLC"}],
        "Smallville": [{"name": "Smallville", "latitude": 1.0, "longitude": 2.0, "country": "Nowhere"}]}

    def by_name(q: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": towns[q.url.params["name"]]})

    with respx.mock() as router:
        n = router.get("https://nominatim.openstreetmap.org/search").mock(
            side_effect=lambda q: httpx.Response(200, json=osm[q.url.params["q"]]))
        search = router.get("https://geocoding-api.open-meteo.com/v1/search").mock(side_effect=by_name)
        f = router.get("https://api.open-meteo.com/v1/forecast").mock(return_value=httpx.Response(200, json={}))
        now, week = app.registry.get("weather_current"), app.registry.get("weather_forecast")
        for args in ({"location": "Goa"}, {"location": " goa "}):
            assert "Goa, India is a whole region" in (await week.call(ctx, args))["error"]
        assert n.call_count == 1 and f.call_count == 0  # looked up once
        weather_mod._places.clear()
        search.side_effect = httpx.ReadTimeout("slow")  # the region is known: never back to Genoa
        assert "Goa, India is a whole region" in (await now.call(ctx, {"location": "Goa"}))["error"]
        search.side_effect = by_name
        app.config.assistant.location = "Goa"  # the user's home: there is nobody to name a town
        home = await now.call(ctx, {})
        assert home["location"] == "Goa, India" and "Put your town in Settings" in home["note"]
        assert f.calls.last.request.url.params["latitude"] == "15.3"
        assert (await now.call(ctx, {"location": "Panaji"}))["location"] == "Panaji, Goa, India"
        city = await now.call(ctx, {"location": "Singapore"})  # a country, and a city with its name
        assert "note" not in city and f.calls.last.request.url.params["latitude"] == "1.29"
        assert (await now.call(ctx, {"location": "Smallville"}))["location"] == "Smallville, Nowhere"  # only the other has it


async def test_weather_without_location_is_friendly(app, ctx):
    app.config.assistant.location = ""
    res = await app.registry.get("weather_current").call(ctx, {})
    assert "Which city" in res["error"]


def test_google_news_rss_parsing():
    items = news_mod.parse_google_news(RSS)
    assert items[0]["title"] == "Monsoon brings heavy rain to Pune"
    assert items[0]["source"] == "The Times of India"
    assert items[0]["url"] == "https://news.google.com/rss/articles/abc"
    assert items[1]["title"] == "Markets rally on rate cut hopes" and items[1]["source"] == "Mint"


async def test_news_top_headlines_uses_country_from_location(app, ctx):
    app.config.assistant.location = "Pune, India"
    with respx.mock() as router:
        route = router.get(url__startswith="https://news.google.com/rss").mock(return_value=httpx.Response(200, text=RSS))
        res = await app.registry.get("news_top_headlines").call(ctx, {})
        url = str(route.calls.last.request.url)
    assert "ceid=IN:en" in url and "gl=IN" in url
    assert res["country"] == "IN" and len(res["articles"]) == 2
    assert set(res) == set(RESULT_KEYS["news_top_headlines"])
    assert set(res["articles"][0]) == set(ITEM_KEYS[("news_top_headlines", "articles")])
    with respx.mock() as router:
        router.get(url__startswith="https://news.google.com/rss").mock(return_value=httpx.Response(200, text=RSS))
        found = await app.registry.get("news_search").call(ctx, {"query": "monsoon"})
    assert set(found) == set(RESULT_KEYS["news_search"])
    assert set(found["articles"][0]) == set(ITEM_KEYS[("news_search", "articles")])


async def test_web_fetch_readable_text(app, ctx, monkeypatch):
    monkeypatch.setattr(web_mod.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.215.14", 0))])
    html = ("<html><head><title>Example</title><script>var x=1;</script></head><body><nav>Menu</nav>"
            "<h1>Hello</h1><p>World &amp; friends</p><footer>foot</footer></body></html>")
    with respx.mock() as router:
        router.get("https://example.com/").mock(return_value=httpx.Response(200, text=html, headers={"content-type": "text/html"}))
        res = await app.registry.get("web_fetch").call(ctx, {"url": "https://example.com/"})
    assert res["title"] == "Example"
    assert set(res) == set(RESULT_KEYS["web_fetch"])
    assert "# Hello" in res["content"] and "World & friends" in res["content"]
    assert "var x" not in res["content"] and "Menu" not in res["content"] and "foot" not in res["content"]


async def test_a_sign_in_page_points_to_the_browser_which_the_run_then_has(app, ctx, monkeypatch):
    monkeypatch.setattr(web_mod.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.215.14", 0))])
    login = '<title>Sign in</title><h1>Members</h1><form><input type="password" name="p"></form>'
    article = login + "<p>" + "A long article that anybody can read. " * 60 + "</p>"  # with a sign-in box at the top
    app.registry.set_hidden("browser", False)
    fetch = app.registry.get("web_fetch")
    with respx.mock() as router:
        router.get("https://club.example/members").mock(return_value=httpx.Response(200, html=login))
        router.get("https://club.example/article").mock(return_value=httpx.Response(200, html=article))
        assert "browser_ask_user" in (await fetch.call(ctx, {"url": "https://club.example/members"}))["sign_in"]
        assert "sign_in" not in await fetch.call(ctx, {"url": "https://club.example/article"})

        app.llm.replies[:] = [[{"id": "c1", "name": "web_fetch", "arguments": {"url": "https://club.example/members"}}], "Done."]
        app.llm.calls.clear()
        messages = [{"role": "user", "content": "Look"}]
        async for _ in app.agent.run_loop(messages, ctx, result=LoopResult(), tool_names=["web_fetch"]):
            pass
    offered = [{t["function"]["name"] for t in c["tools"]} for c in app.llm.calls]
    assert offered[0] == {"web_fetch"}
    assert offered[1] == {"web_fetch", "browser_open", "browser_snapshot", "browser_scroll", "browser_extract", "browser_ask_user"}
    # a run that carries on later (the user signed in, or it was nudged) still has them, one that never met the page doesn't
    for transcript, has in ((messages, True), ([{"role": "user", "content": '{"sign_in": "x"}'}], False)):
        app.llm.replies[:] = ["Done."]
        async for _ in app.agent.run_loop([*transcript], ctx, result=LoopResult(), tool_names=["web_fetch"]):
            pass
        assert ("browser_open" in {t["function"]["name"] for t in app.llm.calls[-1]["tools"]}) is has
    app.registry.set_hidden("browser", True)
    with respx.mock() as router:
        router.get("https://club.example/members").mock(return_value=httpx.Response(200, html=login))
        assert "sign_in" not in await fetch.call(ctx, {"url": "https://club.example/members"})


async def test_a_task_opens_the_users_own_address_in_the_browser_when_it_needs_a_sign_in(app, ctx, monkeypatch):
    monkeypatch.setattr(web_mod.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.215.14", 0))])
    login = '<title>Sign in</title><form><input type="password" name="p"></form>'
    where = {"url": "https://club.example/login", "profile": "default"}
    opened, answer = [], {"url": where["url"], "title": "Sign in", "text": "", "sign_in": "Sign in.", "page": where}

    async def browser_open(ctx, args):
        opened.append(args["url"])
        return answer

    app.registry.set_hidden("browser", False)
    monkeypatch.setattr(app.registry.get("browser_open"), "call", browser_open)
    ctx.extra["asked_addresses"] = ["https://club.example/members"]
    fetch = app.registry.get("web_fetch")
    with respx.mock() as router:
        router.get(url__startswith="https://club.example/").mock(return_value=httpx.Response(200, html=login))
        res = await fetch.call(ctx, {"url": "https://club.example/other"})  # one the run came across
        assert res["sign_in"] and "page" not in res and not opened
        assert (await fetch.call(ctx, {"url": "https://club.example/members/"}))["page"] == where
        answer = {"url": "https://club.example/members", "title": "Members", "text": "Club night on Friday."}  # signed in
        res = await fetch.call(ctx, {"url": "https://club.example/members"})
        assert res["content"] == "Club night on Friday." and set(res) == set(RESULT_KEYS["web_fetch"])
        answer = {"error": "No browser was found."}
        assert "browser_open" in (await fetch.call(ctx, {"url": "https://club.example/members"}))["sign_in"]


async def test_web_fetch_blocks_localhost(app, ctx):
    res = await app.registry.get("web_fetch").call(ctx, {"url": "http://localhost:7777/api/config"})
    assert "isn't allowed" in res["error"]


async def test_charts_url_and_save(app, ctx):
    cfg = {"type": "bar", "data": {"labels": ["a", "b"], "datasets": [{"label": "n", "data": [1, 2]}]}}
    res = await app.registry.get("chart_create_url").call(ctx, {"chart_config": cfg})
    assert res["url"].startswith("https://quickchart.io/chart?")
    bad = await app.registry.get("chart_create_url").call(ctx, {"chart_config": {"type": "nope", "data": {}}})
    assert "Chart type" in bad["error"]
    with respx.mock() as router:
        router.post("https://quickchart.io/chart").mock(
            return_value=httpx.Response(200, content=b"\x89PNG\r\n", headers={"content-type": "image/png"}))
        saved = await app.registry.get("chart_save_image").call(ctx, {"chart_config": cfg, "filename": "steps"})
    assert saved["saved"] == "charts/steps.png"
    assert (paths.files_dir() / "charts" / "steps.png").read_bytes().startswith(b"\x89PNG")
