"""Subordinate 1 - Weather Forecaster: temperature + rain forecast for the trip window."""
from __future__ import annotations

import logging

import httpx
from langchain_core.language_models import BaseChatModel

from travel_agency.llm import ainvoke_structured
from travel_agency.schemas import AgentLogEntry, SeasonalEstimate, WeatherForecast
from travel_agency.state import TravelAgencyState
from travel_agency.tools import weather_api

logger = logging.getLogger(__name__)

SEASONAL_PROMPT = (
    "You are a climatologist. The live forecast is unavailable, so estimate TYPICAL weather "
    "for the given place and dates from seasonal climate normals (e.g. monsoon June-September in "
    "western India). Return exactly one entry per requested date. Be conservative: if rain is "
    "common in that season, mark the day as rain with a realistic precipitation_mm."
)


async def weather_forecaster_node(state: TravelAgencyState, llm: BaseChatModel) -> dict:
    req = state.trip_request
    assert req is not None, "supervisor must parse the request first"

    try:
        place = await weather_api.geocode(req.geocode_query, *req.geocode_fallbacks, req.destination,
                                          country_code=req.country_code)
    except (weather_api.LocationNotFound, httpx.HTTPError) as exc:
        msg = f"Weather Forecaster could not locate '{req.geocode_query}': {exc}"
        return {"fatal_error": msg, "errors": [msg],
                "trace": [AgentLogEntry(agent="weather_forecaster", action="geocode_failed", detail={"error": str(exc)})]}

    try:
        forecast = await weather_api.fetch_daily_forecast(place, req.start_date, req.end_date, state.today)
        action = "live_forecast"
    except weather_api.ForecastUnavailable as exc:
        logger.warning("Falling back to seasonal estimate: %s", exc)
        estimate = await ainvoke_structured(
            llm, SeasonalEstimate, SEASONAL_PROMPT,
            f"Place: {weather_api.format_place(place)} (lat {place['latitude']}, lon {place['longitude']})\n"
            f"Dates: {', '.join(d.isoformat() for d in req.trip_days)}",
        )
        forecast = WeatherForecast(
            location_name=weather_api.format_place(place),
            latitude=place["latitude"], longitude=place["longitude"],
            source="seasonal-estimate", days=estimate.days,
        )
        action = "seasonal_estimate"

    return {
        "weather": forecast,
        "trace": [AgentLogEntry(
            agent="weather_forecaster", action=action,
            detail={"location": forecast.location_name, "overall": forecast.overall,
                    "days": [d.model_dump(mode="json") for d in forecast.days]},
        )],
    }