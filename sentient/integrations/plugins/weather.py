"""Weather. Keyless default: Open-Meteo. Alternative: AccuWeather (API key)."""

from __future__ import annotations

import logging
import unicodedata
from typing import Any

from sentient.integrations.base import IntegrationError, IntegrationPlugin, itool, manager_from
from sentient.integrations.common import http_client
from sentient.integrations.plugins.maps import NOMINATIM
from sentient.tools.base import ToolContext

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# OpenStreetMap area kinds that have many weathers, not one
REGIONS = frozenset({"country", "state", "region", "province", "state_district", "county", "archipelago", "continent"})
_places: dict[str, dict] = {}  # places already looked up: OpenStreetMap asks for answers to be kept
ACCU_BASE = "https://dataservice.accuweather.com"

log = logging.getLogger(__name__)

WMO = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast", 45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Dense drizzle", 56: "Light freezing drizzle", 57: "Freezing drizzle",
    61: "Slight rain", 63: "Rain", 65: "Heavy rain", 66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Slight snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains", 80: "Slight rain showers",
    81: "Rain showers", 82: "Violent rain showers", 85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}


def _location(ctx: ToolContext, location: str | None) -> str:
    loc = (location or "").strip() or manager_from(ctx).app.config.assistant.location.strip()
    if not loc:
        raise IntegrationError("Which city? No location was given and no home location is set in Settings.")
    return loc


async def geocode(location: str) -> dict:
    """Where ``location`` is: ``{name, latitude, longitude, region?}``. OpenStreetMap first, which knows states and regions
    as well as towns; Open-Meteo's own search knows only towns (Goa is Genoa there, and Kerala a village in Finland), so
    it is used when OpenStreetMap can't be reached or has no such place (#692)."""
    key = " ".join(location.lower().split())
    if key in _places:
        return _places[key]
    try:
        place = await _openstreetmap(location)
    except Exception as exc:  # down, slow or answering something else: the other search still works
        log.info("OpenStreetMap could not look up a place for the weather: %s", type(exc).__name__)
        place = None
    if place is None:
        return await _open_meteo_place(location)
    if place["region"]:
        try:
            place = await _town_named(place["region"], place["country"]) or place
        except Exception as exc:  # the region is still right, and not kept: next time the city may be found
            log.info("Could not look for a city called %s: %s", place["region"], type(exc).__name__)
            return place
    if len(_places) >= 200:
        _places.pop(next(iter(_places)))
    _places[key] = place
    return place


async def _openstreetmap(location: str) -> dict | None:
    async with http_client(timeout=8.0) as http:
        r = await http.get(NOMINATIM, params={"q": location, "format": "jsonv2", "limit": 1, "addressdetails": 1,
                                              "accept-language": "en"})
    r.raise_for_status()
    found = r.json()
    if not found:
        return None
    x, where = found[0], found[0].get("address") or {}
    name = x.get("name") or str(x.get("display_name") or location).split(",")[0]
    label = dict.fromkeys(str(n) for n in (name, where.get("state"), where.get("country")) if n)
    return {"name": ", ".join(label), "latitude": float(x["lat"]), "longitude": float(x["lon"]),
            "region": name if x.get("addresstype") in REGIONS else "", "country": str(where.get("country_code") or "").lower()}


async def _town_named(name: str, country: str) -> dict | None:
    """The city a region shares its name with: Tokyo, Singapore, Luxembourg."""
    def plain(text: Any) -> str:
        return "".join(c for c in unicodedata.normalize("NFKD", str(text or "").lower()) if not unicodedata.combining(c))

    for x in await _open_meteo_search(name):
        big = x.get("feature_code") in {"PPLC", "PPLA"} or (
            str(x.get("feature_code") or "").startswith("PPL") and (x.get("population") or 0) >= 500_000)
        if big and plain(x.get("name")) == plain(name) and str(x.get("country_code") or "").lower() == country:
            return {"name": _label(x), "latitude": x["latitude"], "longitude": x["longitude"], "region": ""}
    return None


async def _open_meteo_search(name: str) -> list[dict]:
    async with http_client() as http:
        r = await http.get(GEOCODE_URL, params={"name": name, "count": 10, "language": "en", "format": "json"})
    r.raise_for_status()
    return r.json().get("results") or []


def _label(x: dict) -> str:
    return ", ".join(dict.fromkeys(str(x[k]) for k in ("name", "admin1", "country") if x.get(k)))


async def _open_meteo_place(location: str) -> dict:
    parts = [p.strip() for p in location.split(",") if p.strip()]
    name = parts[0] if parts else location
    rest = [p.lower() for p in parts[1:]]
    results = await _open_meteo_search(name)
    if not results:
        raise IntegrationError(f"Couldn't find a place called '{location}'.")

    def score(x: dict) -> int:
        fields = " ".join(str(x.get(k, "")) for k in ("country", "country_code", "admin1", "admin2")).lower()
        return sum(1 for p in rest if p in fields)

    best = max(results, key=lambda x: (score(x), x.get("population") or 0)) if rest else results[0]
    return {"name": _label(best), "latitude": best["latitude"], "longitude": best["longitude"],
            "timezone": best.get("timezone")}


async def open_meteo(location: str, days: int, *, home: bool = False) -> dict:
    """``home``: the user's own location from Settings, which the model can't make more exact: then a region gives the
    weather in its middle, with a note. A region asked for is refused: its middle may be a mountain top."""
    place = await geocode(location)
    if place.get("region") and not home:
        raise IntegrationError(f"{place['name']} is a whole region with different weather in each part. Call this again "
                               "with a town in it: the one the user means, or else its largest city, and name that town.")
    params = {
        "latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto",
        "forecast_days": max(1, min(days, 16)),
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,"
                   "wind_speed_10m,is_day",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,"
                 "precipitation_sum,sunrise,sunset",
    }
    async with http_client() as http:
        r = await http.get(FORECAST_URL, params=params)
    r.raise_for_status()
    data = r.json()
    cur = data.get("current") or {}
    current = {
        "time": cur.get("time"),
        "condition": WMO.get(cur.get("weather_code"), "Unknown"),
        "temperature_c": cur.get("temperature_2m"),
        "feels_like_c": cur.get("apparent_temperature"),
        "humidity_percent": cur.get("relative_humidity_2m"),
        "precipitation_mm": cur.get("precipitation"),
        "wind_kmh": cur.get("wind_speed_10m"),
        "is_day": bool(cur.get("is_day")),
    }
    d = data.get("daily") or {}
    forecast = []
    for i, day in enumerate(d.get("time") or []):
        def at(key: str, i: int = i):
            vals = d.get(key) or []
            return vals[i] if i < len(vals) else None

        forecast.append({
            "date": day, "condition": WMO.get(at("weather_code"), "Unknown"),
            "min_c": at("temperature_2m_min"), "max_c": at("temperature_2m_max"),
            "rain_chance_percent": at("precipitation_probability_max"), "precipitation_mm": at("precipitation_sum"),
            "sunrise": at("sunrise"), "sunset": at("sunset"),
        })
    note = {"note": f"This is the middle of {place['region']}. Put your town in Settings for the weather where you are."} \
        if place.get("region") else {}
    return {"location": place["name"], **note, "timezone": data.get("timezone"), "provider": "open-meteo",
            "current": current, "forecast": forecast}


async def accuweather(key: str, location: str, days: int) -> dict:
    async with http_client() as http:
        r = await http.get(f"{ACCU_BASE}/locations/v1/cities/search", params={"apikey": key, "q": location})
        r.raise_for_status()
        found = r.json()
        if not found:
            raise IntegrationError(f"AccuWeather couldn't find '{location}'.")
        loc = found[0]
        lk = loc["Key"]
        cur_r = await http.get(f"{ACCU_BASE}/currentconditions/v1/{lk}", params={"apikey": key, "details": "true"})
        cur_r.raise_for_status()
        fc_r = await http.get(f"{ACCU_BASE}/forecasts/v1/daily/5day/{lk}", params={"apikey": key, "metric": "true"})
        fc_r.raise_for_status()
    c = (cur_r.json() or [{}])[0]
    current = {
        "time": c.get("LocalObservationDateTime"), "condition": c.get("WeatherText"),
        "temperature_c": ((c.get("Temperature") or {}).get("Metric") or {}).get("Value"),
        "feels_like_c": ((c.get("RealFeelTemperature") or {}).get("Metric") or {}).get("Value"),
        "humidity_percent": c.get("RelativeHumidity"),
        "wind_kmh": (((c.get("Wind") or {}).get("Speed") or {}).get("Metric") or {}).get("Value"),
        "uv_index": c.get("UVIndex"), "is_day": c.get("IsDayTime"),
    }
    forecast = [{
        "date": (f.get("Date") or "")[:10], "condition": (f.get("Day") or {}).get("IconPhrase"),
        "night": (f.get("Night") or {}).get("IconPhrase"),
        "min_c": ((f.get("Temperature") or {}).get("Minimum") or {}).get("Value"),
        "max_c": ((f.get("Temperature") or {}).get("Maximum") or {}).get("Value"),
    } for f in (fc_r.json().get("DailyForecasts") or [])[:days]]
    name = ", ".join(x for x in (loc.get("LocalizedName"), (loc.get("Country") or {}).get("LocalizedName")) if x)
    return {"location": name, "provider": "accuweather", "current": current, "forecast": forecast}


async def _weather(ctx: ToolContext, location: str | None, days: int) -> dict:
    mgr = manager_from(ctx)
    loc = _location(ctx, location)
    if mgr.app.config.integrations.weather_provider == "accuweather" and await mgr.is_connected("accuweather"):
        c = await mgr.get_credentials("accuweather") or {}
        if c.get("api_key"):
            return await accuweather(c["api_key"], loc, min(days, 5))
    return await open_meteo(loc, days, home=not (location or "").strip())


@itool("weather", "weather_current")
async def weather_current(ctx: ToolContext, location: str | None = None) -> dict:
    """Get the weather right now (condition, temperature, feels-like, humidity, wind) plus today's forecast.
    `location` is a city like "Pune, India"; leave it empty for the user's home location."""
    data = await _weather(ctx, location, 1)
    return {"location": data["location"], **({"note": data["note"]} if data.get("note") else {}),
            "provider": data["provider"], "current": data["current"],
            "today": (data.get("forecast") or [None])[0]}


@itool("weather", "weather_forecast")
async def weather_forecast(ctx: ToolContext, location: str | None = None, days: int = 7) -> dict:
    """Get the daily weather forecast (up to 16 days: min/max temperature, condition, chance of rain).
    `location` is a city like "Pune, India"; leave it empty for the user's home location."""
    return await _weather(ctx, location, max(1, min(int(days or 7), 16)))


class WeatherPlugin(IntegrationPlugin):
    id = "weather"
    display_name = "Weather"
    description = (
        "Current conditions and a 7-day forecast for any place, powered by Open-Meteo with no account or key "
        "needed. Uses your home location from Settings when you don't name a city. You can switch to "
        "AccuWeather by connecting it."
    )
    category = "utilities"
    icon = "weather"
    auth_type = "builtin"
    selection_hint = "Use for the weather right now, temperature, rain or the forecast for any place."
    tools = [weather_current, weather_forecast]


PLUGIN = WeatherPlugin()
