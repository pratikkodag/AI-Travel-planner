from __future__ import annotations
import logging
from datetime import date, timedelta
from typing import Any
import httpx

from app.config import settings


logger = logging.getLogger(__name__)
MAX_WEATHER_FORECAST_DAYS = 16
TOOL_TIMEOUT_SECONDS = min(settings.request_timeout_seconds, 6)


async def serper_search(query: str, num_results: int = 5) -> dict[str, Any]:
    logger.info("Tool serper_search started query=%s", query)
    if not settings.serper_api_key:
        logger.warning("Tool serper_search skipped because SERPER_API_KEY is missing")
        return {"query": query, "results": [], "note": "SERPER_API_KEY is not configured"}
    try:
        async with httpx.AsyncClient(timeout=TOOL_TIMEOUT_SECONDS) as client:
            response = await client.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": settings.serper_api_key, "Content-Type": "application/json"},
                json={"q": query, "num": num_results},
            )
            response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Tool serper_search failed error=%s", _format_http_error(exc))
        return {"query": query, "results": [], "error": str(exc)}
    data = response.json()
    logger.info("Tool serper_search completed results=%s", len(data.get("organic", [])))
    return {
        "query": query,
        "results": [
            {
                "title": item.get("title"),
                "link": item.get("link"),
                "snippet": item.get("snippet"),
            }
            for item in data.get("organic", [])[:num_results]
        ],
    }


async def geocode_place(place: str) -> dict[str, Any] | None:
    logger.info("Tool geocode_place started place=%s", place)
    try:
        async with httpx.AsyncClient(timeout=TOOL_TIMEOUT_SECONDS) as client:
            response = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": place, "count": 1, "language": "en", "format": "json"},
            )
            response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Tool geocode_place failed place=%s error=%s", place, _format_http_error(exc))
        return None
    results = response.json().get("results", [])
    if not results:
        logger.warning("Tool geocode_place returned no results place=%s", place)
        return None
    first = results[0]
    return {
        "name": first.get("name"),
        "country": first.get("country"),
        "latitude": first.get("latitude"),
        "longitude": first.get("longitude"),
        "timezone": first.get("timezone"),
    }


async def get_weather(destination: str, start_date: date, end_date: date) -> dict[str, Any]:
    logger.info("Tool get_weather started destination=%s start=%s end=%s", destination, start_date, end_date)
    today = date.today()
    max_forecast_date = today + timedelta(days=MAX_WEATHER_FORECAST_DAYS - 1)
    if start_date > max_forecast_date or end_date < today:
        logger.info(
            "Tool get_weather skipped because dates are outside forecast range destination=%s today=%s max=%s",
            destination,
            today,
            max_forecast_date,
        )
        return {
            "destination": destination,
            "daily": {},
            "note": (
                "Weather forecast is not available for these travel dates. "
                f"Open-Meteo forecast data is only requested for trips between {today.isoformat()} "
                f"and {max_forecast_date.isoformat()}."
            ),
        }

    forecast_start = max(start_date, today)
    forecast_end = min(end_date, max_forecast_date)
    location = await geocode_place(destination)
    if not location:
        logger.warning("Tool get_weather skipped because geocoding failed destination=%s", destination)
        return {"destination": destination, "forecast": [], "note": "Destination could not be geocoded"}
    try:
        async with httpx.AsyncClient(timeout=TOOL_TIMEOUT_SECONDS) as client:
            response = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": location["latitude"],
                    "longitude": location["longitude"],
                    "start_date": forecast_start.isoformat(),
                    "end_date": forecast_end.isoformat(),
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
                    "timezone": location.get("timezone") or "auto",
                },
            )
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        logger.warning(
            "Tool get_weather unavailable status=%s destination=%s",
            exc.response.status_code,
            destination,
        )
        return {
            "location": location,
            "daily": {},
            "note": "Weather forecast is unavailable for the requested date range.",
            "error": exc.response.text[:300],
        }
    except httpx.HTTPError as exc:
        logger.warning("Tool get_weather failed error=%s", _format_http_error(exc))
        return {"location": location, "daily": {}, "error": str(exc)}
    logger.info("Tool get_weather completed destination=%s", destination)
    return {
        "location": location,
        "requested_dates": {"start_date": start_date.isoformat(), "end_date": end_date.isoformat()},
        "forecast_dates": {"start_date": forecast_start.isoformat(), "end_date": forecast_end.isoformat()},
        "daily": response.json().get("daily", {}),
    }


async def find_attractions(destination: str, interests: list[str], limit: int = 8) -> dict[str, Any]:
    logger.info("Tool find_attractions started destination=%s limit=%s", destination, limit)
    if not settings.opentripmap_api_key:
        logger.warning("Tool find_attractions skipped because OPENTRIPMAP_API_KEY is missing")
        return {
            "destination": destination,
            "places": [],
            "note": "OPENTRIPMAP_API_KEY is not configured",
        }
    location = await opentripmap_geoname(destination)
    if not location:
        logger.warning("Tool find_attractions skipped because OpenTripMap geoname failed destination=%s", destination)
        return {"destination": destination, "places": [], "note": "Destination could not be geocoded by OpenTripMap"}
    kinds = _map_interests_to_kinds(interests)
    requested_limit = max(limit, 12)
    try:
        async with httpx.AsyncClient(timeout=TOOL_TIMEOUT_SECONDS) as client:
            response = await client.get(
                "https://api.opentripmap.com/0.1/en/places/radius",
                params={
                    "radius": 5000,
                    "lon": location["longitude"],
                    "lat": location["latitude"],
                    "kinds": kinds,
                    "rate": "2",
                    "limit": requested_limit,
                    "apikey": settings.opentripmap_api_key,
                    "format": "json",
                },
            )
            response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Tool find_attractions failed error=%s", _format_http_error(exc))
        return {"destination": destination, "location": location, "places": [], "error": str(exc)}
    places = [
        {
            "name": item.get("name") or "Unnamed place",
            "kinds": item.get("kinds"),
            "distance_meters": item.get("dist"),
            "coordinates": item.get("point"),
        }
        for item in response.json()
        if item.get("name")
    ]
    logger.info("Tool find_attractions completed destination=%s places=%s", destination, len(places))
    return {"destination": destination, "location": location, "places": places[:limit]}


async def opentripmap_geoname(place: str) -> dict[str, Any] | None:
    logger.info("Tool opentripmap_geoname started place=%s", place)
    try:
        async with httpx.AsyncClient(timeout=TOOL_TIMEOUT_SECONDS) as client:
            response = await client.get(
                "https://api.opentripmap.com/0.1/en/places/geoname",
                params={"name": place, "apikey": settings.opentripmap_api_key},
            )
            response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Tool opentripmap_geoname failed place=%s error=%s", place, _format_http_error(exc))
        return None
    data = response.json()
    if data.get("status") and data["status"] != "OK":
        logger.warning("Tool opentripmap_geoname returned status=%s place=%s", data.get("status"), place)
        return None
    if data.get("lon") is None or data.get("lat") is None:
        logger.warning("Tool opentripmap_geoname returned no coordinates place=%s", place)
        return None
    return {
        "name": data.get("name") or place,
        "country": data.get("country"),
        "latitude": data.get("lat"),
        "longitude": data.get("lon"),
    }


def allocate_budget(budget_min: float, budget_max: float, travelers: int, days: int) -> dict[str, Any]:
    logger.info("Tool allocate_budget started travelers=%s days=%s", travelers, days)
    total = (budget_min + budget_max) / 2
    categories = {
        "lodging": 0.38,
        "food": 0.24,
        "activities": 0.20,
        "local_transport": 0.12,
        "buffer": 0.06,
    }
    return {
        "total_midpoint": round(total, 2),
        "per_traveler": round(total / travelers, 2),
        "per_day": round(total / max(days, 1), 2),
        "categories": {name: round(total * pct, 2) for name, pct in categories.items()},
    }


# Mapping from plain-language keywords → OpenTripMap kind categories.
# This covers the full range of OTM kinds so any reasonable user interest
# or feedback comment maps to a real category without hardcoding venue names.
_INTEREST_KIND_MAP: list[tuple[list[str], set[str]]] = [
    (["museum", "history", "historical", "heritage", "culture", "cultural", "art", "gallery"],
     {"museums", "cultural", "historic"}),
    (["nature", "park", "hike", "hiking", "outdoor", "outdoors", "garden", "botanical",
      "forest", "wildlife", "reserve", "national park"],
     {"natural", "parks", "gardens"}),
    (["food", "restaurant", "cafe", "eat", "dining", "cuisine", "street food", "market food"],
     {"foods"}),
    (["religion", "temple", "church", "mosque", "shrine", "cathedral", "monastery", "spiritual"],
     {"religion"}),
    (["sport", "stadium", "arena", "cricket", "football", "soccer", "tennis", "golf",
      "basketball", "hockey", "athletics", "swimming", "gym", "fitness", "sports complex"],
     {"sport"}),
    (["beach", "coast", "sea", "ocean", "waterfront", "lake", "river", "water"],
     {"beaches", "natural"}),
    (["architecture", "building", "monument", "landmark", "tower", "bridge", "palace", "castle",
      "fort", "fortress", "ruins", "ancient"],
     {"architecture", "historic", "cultural"}),
    (["shopping", "market", "mall", "bazaar", "souk", "flea market", "craft"],
     {"shops", "markets"}),
    (["nightlife", "bar", "club", "pub", "entertainment", "theatre", "theater", "cinema",
      "concert", "music", "show"],
     {"amusements", "urban_environment"}),
    (["zoo", "aquarium", "planetarium", "science", "kids", "family", "amusement", "theme park"],
     {"amusements", "cultural"}),
    (["viewpoint", "scenic", "panorama", "lookout", "observation"],
     {"natural", "interesting_places"}),
]


def _map_interests_to_kinds(interests: list[str]) -> str:
    """Map any list of interest/feedback keywords to OpenTripMap kind categories.

    Uses a broad keyword table so user comments like "I want a garden" or
    "I want to visit the stadium" resolve to the right OTM kind automatically,
    without needing hardcoded venue names.
    """
    joined = " ".join(interests).lower()
    kinds: set[str] = {"interesting_places"}   # always include as catch-all
    for keywords, otm_kinds in _INTEREST_KIND_MAP:
        if any(kw in joined for kw in keywords):
            kinds.update(otm_kinds)
    return ",".join(sorted(kinds))


def _format_http_error(exc: httpx.HTTPError) -> str:
    message = str(exc)
    if message:
        return message
    return exc.__class__.__name__