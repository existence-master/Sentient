from __future__ import annotations

from datetime import date, timedelta

import httpx
import pytest
import respx

from sentient.agent.toolselect import ToolSelector, triggered_prefixes
from sentient.integrations.base import IntegrationError
from sentient.integrations.plugins.currency import (
    ALIASES,
    API,
    CURRENCIES,
    UNCLEAR,
    _day,
    currency_code,
)
from sentient.tools.rules import brings_untrusted


def rates(day: str, **values: float) -> httpx.Response:
    return httpx.Response(200, json={"amount": 1.0, "base": "X", "date": day, "rates": values})


async def convert(app, ctx, **args) -> dict:
    return await app.registry.get("currency_convert").call(ctx, args)


async def test_converts_with_the_latest_rate_and_says_its_day(app, ctx):
    with respx.mock() as router:
        route = router.get(f"{API}/latest").mock(return_value=rates("2026-12-31", INR=93.53))
        res = await convert(app, ctx, amount=250, from_currency="US dollars", to_currency="rupees")
    assert dict(route.calls.last.request.url.params) == {"base": "USD", "symbols": "INR"}  # the amount stays here
    assert res["result"] == 23382.5 and res["rate"] == 93.53 and res["amount"] == 250
    assert (res["from"], res["to"], res["rate_date"]) == ("USD", "INR", "2026-12-31")
    assert "Rates from 31 December 2026" in res["note"]


async def test_a_past_weekend_has_the_rate_of_the_day_before(app, ctx):
    with respx.mock() as router:
        router.get(f"{API}/2026-08-15").mock(return_value=rates("2026-08-14", GBP=0.8545))
        res = await convert(app, ctx, amount=100, from_currency="€", to_currency="pounds", date="2026-08-15")
    assert res["result"] == 85.45 and res["rate_date"] == "2026-08-14" and "14 August 2026" in res["note"]


async def test_a_small_sum_does_not_become_zero(app, ctx):
    with respx.mock() as router:
        router.get(f"{API}/latest").mock(return_value=rates("2026-12-31", USD=0.000053989))
        res = await convert(app, ctx, amount=10, from_currency="IDR", to_currency="USD")
    assert res["result"] == 0.0005399


@pytest.mark.parametrize(("said", "code"), [
    ("INR", "INR"), ("inr", "INR"), ("rupees", "INR"), ("₹", "INR"), ("dollars", "USD"), ("$", "USD"), ("€", "EUR"),
    (" Swiss  Francs ", "CHF"), ("Mexican pesos", "MXN"), ("Swedish crowns", "SEK"), ("kronor", "SEK"),
    ("Polish Złoty", "PLN"), ("yen", "JPY"), ("Canadian dollars", "CAD"),
    ("NZ dollars", "NZD"),
])
def test_what_people_call_a_currency(said, code):
    assert currency_code(said) == code


@pytest.mark.parametrize(("said", "choices"), [
    ("pesos", ("MXN", "PHP")), ("crowns", ("SEK", "NOK", "DKK", "CZK", "ISK")), ("kroner", ("NOK", "DKK")),
    ("¥", ("JPY", "CNY")),
])
def test_an_unclear_name_lists_the_choices(said, choices):
    with pytest.raises(IntegrationError) as err:
        currency_code(said)
    assert [c for c in CURRENCIES if f"({c})" in str(err.value)] == sorted(choices)


@pytest.mark.parametrize(("args", "says"), [
    ({"from_currency": "AED"}, "Search the web"),
    ({"from_currency": "Pakistani rupees"}, "Search the web"),  # never taken for Indian ones
    ({"from_currency": "pesos"}, "more than one currency"),
    ({"from_currency": ""}, "Which currency"),
    ({"from_currency": "euros"}, "same currency"),
    ({"date": "15 August"}, "2026-08-15"),
    ({"date": (date.today() + timedelta(days=3)).isoformat()}, "in the future"),
    ({"date": "1990-01-01"}, "4 January 1999"),
    ({"amount": float("nan")}, "must be a number"),
])
async def test_what_it_cannot_convert_is_a_plain_error_without_a_request(app, ctx, args, says):
    with respx.mock():  # any request would fail the test
        res = await convert(app, ctx, **{"amount": 5, "from_currency": "USD", "to_currency": "EUR", **args})
    assert set(res) == {"error"} and says in res["error"]


def test_a_coming_day_points_at_the_last_one():
    today = date(2027, 1, 2)
    for said, last in (("2027-08-15", "2026-08-15"), ("2027-01-03", "2026-01-03"), ("2028-02-29", "2024-02-29")):
        with pytest.raises(IntegrationError, match=f"in the future.* with date {last}"):
            _day(said, today)


@pytest.mark.parametrize("answer", [rates("1999-01-04"), httpx.Response(404, json={"message": "not found"})])
async def test_a_currency_the_bank_did_not_list_yet(app, ctx, answer):
    with respx.mock() as router:
        router.get(f"{API}/1999-01-04").mock(return_value=answer)
        res = await convert(app, ctx, amount=1, from_currency="EUR", to_currency="INR", date="1999-01-04")
    assert "no EUR to INR rate for 4 January 1999" in res["error"]


async def test_it_is_a_built_in_whose_facts_are_trusted(app):
    item = next(i for i in await app.integrations.list_integrations() if i["id"] == "currency")
    assert item["connected"] is True and item["auth_type"] == "builtin"
    assert not brings_untrusted(app.registry.get("currency_convert"))


@pytest.mark.parametrize("question", [
    "What's 250 US dollars in rupees?", "how much was 100 euros in pounds on 15 August?", "convert 50 GBP to INR",
    "$40 in yen", "100 USD in SEK", "100 euros in Indian rupees", "20 dollars in ₱", "convert 50 euros to quid", "100 euros in bucks",
    "100 euros in NZ dollars",
    "How many pesos is 20 dollars?", "what's the exchange rate for the euro",
])
async def test_a_small_model_is_offered_it_without_an_embedding_model(app, monkeypatch, question):
    async def no_model(*args, **kwargs):
        raise RuntimeError("no embedding model")

    monkeypatch.setattr(app.llm, "embed", no_model)
    assert "currency_convert" in await ToolSelector(app).select(question, model="ollama_chat/qwen3:8b")


# Codes and names that mostly mean something else after "in" or "to".
EVERYDAY = {"PHP", "RON", "TRY", "real", "won", "ft", "kr", "nis", "rm", "rp", "rs", "rs."}


@pytest.mark.parametrize("said", sorted({*CURRENCIES, *ALIASES, *UNCLEAR} - EVERYDAY))
def test_every_name_it_understands_is_a_reason_to_offer_it(said):
    assert "currency_" in triggered_prefixes(f"What's 100 CHF in {said}?")


@pytest.mark.parametrize("text", [
    "Email Sam that lunch was 50 dollars", "I want to try the new cafe", "Write a script in PHP", "Send it to Ron",
    "Is that so in real life?", "How many won a prize?",
])
def test_what_is_not_about_exchange_rates(text):
    assert "currency_" not in triggered_prefixes(text)
