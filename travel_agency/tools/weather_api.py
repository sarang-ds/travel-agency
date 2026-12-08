"""Open-Meteo geocoding + daily forecast (free, no API key). Replaces agent.get_current_weather."""
from __future__ import annotations

from datetime import date
from typing import Any

import httpx

from travel_agency.schemas import DailyForecast, SkyCondition, WeatherForecast

HTTP_TIMEOUT = 10
FORECAST_HORIZON_DAYS = 16

WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "rime fog", 51: "light drizzle", 53: "drizzle",
    55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 80: "rain showers",
    81: "heavy rain showers", 82: "violent rain showers", 95: "thunderstorm",
    96: "thunderstorm with hail", 99: "severe thunderstorm with hail",
}


class LocationNotFound(LookupError):
    pass


class ForecastUnavailable(RuntimeError):
    pass


def wmo_to_condition(code: int | None) -> SkyCondition:
    if code is None:
        return "unknown"
    if code in (0, 1):
        return "clear"
    if code in (2, 3):
        return "cloudy"
    if code in (45, 48):
        return "fog"
    if 51 <= code <= 57:
        return "drizzle"
    if 61 <= code <= 67 or 80 <= code <= 82:
        return "rain"
    if 71 <= code <= 77 or code in (85, 86):
        return "snow"
    if code >= 95:
        return "thunderstorm"
    return "unknown"


async def geocode(*queries: str, country_code: str | None = None) -> dict[str, Any]:
    """Return the first Open-Meteo geocoding hit for the first query that resolves (within `country_code` if given)."""
    for query in filter(None, (q.strip() for q in queries)):
        params: dict[str, Any] = {"name": query, "count": 1}
        if country_code:
            params["countryCode"] = country_code.upper()
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            resp = await client.get("https://geocoding-api.open-meteo.com/v1/search", params=params)
        resp.raise_for_status()
        results = resp.json().get("results")
        if results:
            return results[0]
    raise LocationNotFound(f"Could not find a location for {queries!r}.")


async def fetch_daily_forecast(place: dict[str, Any], start: date, end: date, today: date) -> WeatherForecast:
    if (end - today).days >= FORECAST_HORIZON_DAYS or start < today:
        raise ForecastUnavailable(f"Live forecast only covers today..+{FORECAST_HORIZON_DAYS - 1} days.")
    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            resp = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "daily": ",".join([
                        "weather_code", "temperature_2m_max", "temperature_2m_min",
                        "precipitation_sum", "precipitation_probability_max", "wind_speed_10m_max",
                    ]),
                    "timezone": "auto",
                    "start_date": start.isoformat(),
                    "end_date": end.isoformat(),
                },
            )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise ForecastUnavailable(f"Open-Meteo request failed: {exc!r}") from exc

    payload = resp.json()
    daily = payload["daily"]
    days = [
        DailyForecast(
            day=daily["time"][i],
            condition=wmo_to_condition(daily["weather_code"][i]),
            description=WEATHER_CODES.get(daily["weather_code"][i], "unknown"),
            temp_min_c=daily["temperature_2m_min"][i],
            temp_max_c=daily["temperature_2m_max"][i],
            precipitation_mm=daily["precipitation_sum"][i] or 0.0,
            precipitation_probability_pct=daily["precipitation_probability_max"][i],
            wind_speed_max_kmh=daily["wind_speed_10m_max"][i],
        )
        for i in range(len(daily["time"]))
    ]
    return WeatherForecast(
        location_name=format_place(place),
        latitude=place["latitude"],
        longitude=place["longitude"],
        timezone=payload.get("timezone", "auto"),
        source="open-meteo",
        days=days,
    )


def format_place(place: dict[str, Any]) -> str:
    parts = [place.get("name"), place.get("admin1"), place.get("country")]
    return ", ".join(p for p in parts if p)