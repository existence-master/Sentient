"""Which address Google Custom Search calls: Google by default, the connected base_url when one is set."""

from __future__ import annotations

import httpx
import pytest
import respx

from sentient.integrations.base import IntegrationError
from sentient.integrations.plugins.alternatives import GoogleCSEPlugin
from sentient.integrations.plugins.search import GOOGLE_CSE_URL, google_cse_search

OTHER = "http://search.example.test/customsearch/v1"
ITEMS = {"items": [{"title": "T", "link": "https://example.com/a", "snippet": "S"}]}


def test_default_address_is_google():
    assert GOOGLE_CSE_URL == "https://www.googleapis.com/customsearch/v1"


@respx.mock
async def test_search_calls_google_without_base_url():
    route = respx.get(GOOGLE_CSE_URL).mock(return_value=httpx.Response(200, json=ITEMS))
    rows = await google_cse_search("k", "cx1", "sentient", 3)
    assert route.called
    assert route.calls.last.request.url.params["cx"] == "cx1"
    assert rows == [{"title": "T", "url": "https://example.com/a", "snippet": "S"}]


@respx.mock
async def test_search_calls_base_url_with_the_same_params():
    google = respx.get(GOOGLE_CSE_URL)
    route = respx.get(OTHER).mock(return_value=httpx.Response(200, json=ITEMS))
    rows = await google_cse_search("k", "cx1", "sentient", 3, OTHER)
    params = route.calls.last.request.url.params
    assert (params["key"], params["cx"], params["q"], params["num"]) == ("k", "cx1", "sentient", "3")
    assert not google.called
    assert rows[0]["url"] == "https://example.com/a"


@respx.mock
async def test_connect_without_base_url_checks_google_and_stores_no_address():
    route = respx.get(GOOGLE_CSE_URL).mock(return_value=httpx.Response(200, json=ITEMS))
    creds, _ = await GoogleCSEPlugin().validate({"api_key": "k", "cx": "cx1", "base_url": " "}, None)
    assert route.called
    assert creds == {"api_key": "k", "cx": "cx1"}


@respx.mock
async def test_connect_with_base_url_checks_it_and_stores_it():
    google = respx.get(GOOGLE_CSE_URL)
    route = respx.get(OTHER).mock(return_value=httpx.Response(200, json=ITEMS))
    creds, _ = await GoogleCSEPlugin().validate({"api_key": "k", "cx": "cx1", "base_url": OTHER}, None)
    assert route.called and not google.called
    assert creds == {"api_key": "k", "cx": "cx1", "base_url": OTHER}


@respx.mock
async def test_search_keeps_the_query_already_in_base_url():
    route = respx.get(OTHER).mock(return_value=httpx.Response(200, json=ITEMS))
    await google_cse_search("k", "cx1", "sentient", 3, OTHER + "?tenant=abc")
    params = route.calls.last.request.url.params
    assert (params["tenant"], params["cx"], params["q"]) == ("abc", "cx1", "sentient")


@respx.mock
async def test_connect_keeps_the_query_already_in_base_url():
    route = respx.get(OTHER).mock(return_value=httpx.Response(200, json=ITEMS))
    creds, _ = await GoogleCSEPlugin().validate({"api_key": "k", "cx": "cx1", "base_url": OTHER + "?tenant=abc"}, None)
    params = route.calls.last.request.url.params
    assert (params["tenant"], params["cx"]) == ("abc", "cx1")
    assert creds["base_url"] == OTHER + "?tenant=abc"


@respx.mock
async def test_connect_rejects_a_malformed_address():
    with pytest.raises(IntegrationError):
        await GoogleCSEPlugin().validate({"api_key": "k", "cx": "cx1", "base_url": "https://example.test:notaport"}, None)


@respx.mock
async def test_connect_reports_an_unreachable_address_as_an_integration_error():
    respx.get(OTHER).mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(IntegrationError):
        await GoogleCSEPlugin().validate({"api_key": "k", "cx": "cx1", "base_url": OTHER}, None)


@pytest.mark.parametrize("answer", [
    httpx.Response(200, text="<html>Sign in</html>", headers={"Content-Type": "text/html"}),
    httpx.Response(200, json=[1, 2]),
])
@respx.mock
async def test_connect_rejects_an_address_that_does_not_answer_with_a_json_object(answer):
    respx.get(OTHER).mock(return_value=answer)
    with pytest.raises(IntegrationError):
        await GoogleCSEPlugin().validate({"api_key": "k", "cx": "cx1", "base_url": OTHER}, None)


async def test_connect_rejects_a_non_http_address():
    with pytest.raises(IntegrationError):
        await GoogleCSEPlugin().validate({"api_key": "k", "cx": "cx1", "base_url": "file:///etc/passwd"}, None)


async def test_a_plain_http_address_on_the_internet_is_refused_before_the_key_is_sent(app):
    with respx.mock() as router, pytest.raises(IntegrationError, match="https://"):
        await app.integrations.connect("google_cse", {"api_key": "k", "cx": "c", "base_url": "http://search.example.com/v1"})
    assert not router.calls


async def test_a_redirect_never_takes_the_key_along(app):
    with respx.mock(assert_all_called=False) as router:
        first = router.get(url__startswith="https://search.example.com/").mock(
            return_value=httpx.Response(302, headers={"Location": "http://elsewhere.example.com/?key=k"}))
        other = router.get(url__startswith="http://elsewhere.example.com/")
        with pytest.raises(IntegrationError, match="another address"):
            await app.integrations.connect("google_cse", {"api_key": "k", "cx": "c", "base_url": "https://search.example.com/v1"})
        with pytest.raises(httpx.HTTPStatusError):
            await google_cse_search("k", "c", "q", 1, "https://search.example.com/v1")
    assert first.call_count == 2 and not other.called


@pytest.mark.parametrize("address", ["http://134744072/v1", "http://0x08080808/v1", "http://[::1"])
async def test_an_address_that_only_looks_local_is_refused_before_the_key_is_sent(app, address):
    with respx.mock() as router, pytest.raises(IntegrationError):
        await app.integrations.connect("google_cse", {"api_key": "k", "cx": "c", "base_url": address})
    assert not router.calls
