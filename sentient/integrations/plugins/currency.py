"""Currency conversion with the European Central Bank's daily rates, served by Frankfurter. No key needed."""

from __future__ import annotations

import math
from datetime import date as Date
from datetime import datetime

from sentient.integrations.base import IntegrationError, IntegrationPlugin, itool
from sentient.integrations.common import http_client
from sentient.tools.base import ToolContext
from sentient.tools.builtin.time_tool import resolve_tz

API = "https://api.frankfurter.dev/v1"
FIRST_DAY = Date(1999, 1, 4)  # the bank's first rates

# code: (name, other things people call it), for every currency the bank lists
CURRENCIES: dict[str, tuple[str, ...]] = {
    "AUD": ("Australian dollar", "aussie dollar", "a$", "au$"),
    "BRL": ("Brazilian real", "real", "reais", "brazilian reais", "r$"),
    "CAD": ("Canadian dollar", "c$", "ca$"),
    "CHF": ("Swiss franc", "franc"),
    "CNY": ("Chinese yuan", "yuan", "renminbi", "chinese renminbi", "rmb", "cn¥", "元"),
    "CZK": ("Czech koruna", "koruna", "czech crown", "kč"),
    "DKK": ("Danish krone", "danish kroner", "danish crown"),
    "EUR": ("euro", "€"),
    "GBP": ("British pound", "pound", "pound sterling", "pounds sterling", "sterling", "quid", "uk pound", "£"),
    "HKD": ("Hong Kong dollar", "hk$"),
    "HUF": ("Hungarian forint", "forint", "ft"),
    "IDR": ("Indonesian rupiah", "rupiah", "rp"),
    "ILS": ("Israeli shekel", "shekel", "new shekel", "israeli new shekel", "nis", "₪"),
    "INR": ("Indian rupee", "rupee", "rs", "rs.", "₹"),
    "ISK": ("Icelandic króna", "icelandic krona", "icelandic kronur", "icelandic crown"),
    "JPY": ("Japanese yen", "yen", "jp¥", "円"),
    "KRW": ("South Korean won", "korean won", "won", "₩"),
    "MXN": ("Mexican peso", "mx$"),
    "MYR": ("Malaysian ringgit", "ringgit", "rm"),
    "NOK": ("Norwegian krone", "norwegian kroner", "norwegian crown"),
    "NZD": ("New Zealand dollar", "nz dollar", "kiwi dollar", "nz$"),
    "PHP": ("Philippine peso", "filipino peso", "₱"),
    "PLN": ("Polish złoty", "polish zloty", "zloty", "złoty", "zł"),
    "RON": ("Romanian leu", "romanian lei", "leu", "lei"),
    "SEK": ("Swedish krona", "swedish kronor", "swedish crown"),
    "SGD": ("Singapore dollar", "s$", "sg$"),
    "THB": ("Thai baht", "baht", "฿"),
    "TRY": ("Turkish lira", "lira", "₺"),
    "USD": ("US dollar", "dollar", "american dollar", "united states dollar", "u.s. dollar", "us$", "$", "buck"),
    "ZAR": ("South African rand", "rand"),
}
ALIASES = {name.lower(): code for code, names in CURRENCIES.items() for name in names}
_CROWNS = ("SEK", "NOK", "DKK", "CZK", "ISK")
UNCLEAR: dict[str, tuple[str, ...]] = {
    "peso": ("MXN", "PHP"), "crown": _CROWNS, "kr": _CROWNS, "krona": ("SEK", "ISK"), "kronor": ("SEK",),
    "kronur": ("ISK",), "krone": ("NOK", "DKK"), "kroner": ("NOK", "DKK"), "¥": ("JPY", "CNY"),
}


def currency_code(said: str) -> str:
    """The bank's code for what someone calls a currency. Unclear and unlisted ones raise a sentence for the model."""
    text = " ".join(str(said or "").split())
    if not text:
        raise IntegrationError("Which currency? Give both the one to convert from and the one to convert to.")
    if text.upper() in CURRENCIES:
        return text.upper()
    low = text.lower()
    for name in (low, low.removesuffix("s")):  # "rupees", "US dollars"
        if name in ALIASES:
            return ALIASES[name]
        if codes := UNCLEAR.get(name):
            if len(codes) == 1:
                return codes[0]
            choices = ", ".join(f"{CURRENCIES[c][0]} ({c})" for c in codes)
            raise IntegrationError(f"'{text}' can mean more than one currency: {choices}. Ask the user which one.")
    raise IntegrationError(f"The European Central Bank has no rate for '{text}'. Search the web for this one instead.")


def _day(said: str, today: Date) -> Date | None:
    """The past day asked for, or None for the latest rates."""
    text = (said or "").strip()
    if not text or text.lower() in {"today", "latest", "now"}:
        return None
    try:
        day = Date.fromisoformat(text)
    except ValueError as exc:
        raise IntegrationError(f"'{text}' isn't a date I can read. Write it like 2026-08-15.") from exc
    if day > today:
        last = _last_time(day, today)
        raise IntegrationError(f"{_spoken(day)} is in the future, so there is no rate for it yet. If the user gave no year, "
                               f"they mean {_spoken(last)}: call this again with date {last.isoformat()}.")
    if day < FIRST_DAY:
        raise IntegrationError(f"The European Central Bank's rates start on {_spoken(FIRST_DAY)}.")
    return None if day == today else day


def _last_time(day: Date, today: Date) -> Date:
    """The same day in the last year that has had it: a small model writes the coming 15 August for "on 15 August"."""
    year = today.year
    while True:
        try:
            if (last := day.replace(year=year)) <= today:
                return last
        except ValueError:  # 29 February
            pass
        year -= 1


def _spoken(day: Date) -> str:
    return f"{day.day} {day:%B %Y}"


def _rounded(value: float) -> float:
    """Two decimals, and four digits for less than 1, so that a small sum doesn't become 0."""
    return round(value, 2) if abs(value) >= 1 else float(f"{value:.4g}")


@itool("currency", "currency_convert")
async def currency_convert(ctx: ToolContext, amount: float, from_currency: str, to_currency: str,
                           date: str = "") -> dict:
    """Convert money from one currency to another with the European Central Bank's daily rate. It does the sum: give
    the user `result` and say which day the rate is from. Currencies are codes or names ("INR", "rupees", "$").
    `date` is a past day like "2026-08-15"; leave it empty for the latest rate."""
    if not math.isfinite(amount):
        raise IntegrationError("The amount must be a number.")
    source, target = currency_code(from_currency), currency_code(to_currency)
    if source == target:
        raise IntegrationError(f"Both are the same currency ({source}), so there is nothing to convert.")
    day = _day(date, datetime.now(resolve_tz(ctx.config.assistant.timezone)).date())
    async with http_client() as http:
        r = await http.get(f"{API}/{day or 'latest'}", params={"base": source, "symbols": target})
    data = {} if r.status_code == 404 else r.raise_for_status().json()
    rate = (data.get("rates") or {}).get(target)
    if not rate:  # some currencies joined the list later than others
        when = f" for {_spoken(day)}" if day else ""
        raise IntegrationError(f"The European Central Bank has no {source} to {target} rate{when}. "
                               "Search the web for this one instead.")
    return {"amount": amount, "from": source, "to": target, "result": _rounded(amount * rate), "rate": rate,
            "rate_date": data["date"],
            "note": f"Rates from {_spoken(Date.fromisoformat(data['date']))}, by the European Central Bank. "
                    "There are none on weekends and holidays."}


class CurrencyPlugin(IntegrationPlugin):
    id = "currency"
    display_name = "Currency"
    description = (
        "Converts money between 30 currencies with the European Central Bank's daily rates, today or on a past day. "
        "Served by Frankfurter with no account or key needed."
    )
    category = "utilities"
    icon = "currency"
    auth_type = "builtin"
    selection_hint = "Use for exchange rates and converting money between currencies."
    tools = [currency_convert]


PLUGIN = CurrencyPlugin()
