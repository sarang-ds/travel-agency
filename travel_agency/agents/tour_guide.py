"""Subordinate 2 - Tour Guide: hikes, restaurants and sights conditioned on the forecast."""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from travel_agency.llm import ainvoke_structured, invoke_structured
from travel_agency.schemas import AgentLogEntry, TourPlan, WeatherForecast
from travel_agency.state import TravelAgencyState

MAX_ATTEMPTS = 2

SYSTEM_PROMPT = """You are an expert local tour guide. Build a day-by-day plan of HIKING TRAILS,
RESTAURANTS and SIGHTS for the destination. Only recommend real, named places near the destination.

Weather rules (MANDATORY, apply per day using that day's forecast):
- is_wet=true or condition rain/drizzle/thunderstorm: prefer indoor_or_covered sights (museums, caves,
  forts with shelter, temples, cafes), only EASY wet-weather-safe trails (paved, forested, no cliffs or
  river crossings), and never hard hikes. Mention mud/leeches/slippery rock where relevant.
- condition thunderstorm: NO exposed outdoor hikes or viewpoints at all that day.
- dry/clear days: favour scenic ridge hikes, sunrise/sunset viewpoints and outdoor sights.
- temp_max_c >= 30: schedule hikes in the morning; temp_min_c <= 10: note warm layers.
Every activity's `day` must be one of the forecast dates, and `weather_rationale` must cite that day's
forecast. Fill `gear_hints` with concrete gear each activity needs (the Packer relies on it).
Include at least one hike, one restaurant and one sight."""


def find_weather_conflicts(tour: TourPlan, weather: WeatherForecast) -> list[str]:
    """Deterministic guardrail so the plan is provably conditioned on the forecast."""
    problems = []
    for a in tour.activities:
        day = weather.for_day(a.day)
        if day is None:
            problems.append(f"'{a.name}' is scheduled on {a.day}, which is outside the trip dates.")
            continue
        if day.condition == "thunderstorm" and a.category in ("hike", "sight") and not a.indoor_or_covered:
            problems.append(f"'{a.name}' is an exposed outdoor activity on {a.day} (thunderstorm forecast).")
        if day.is_wet and a.category == "hike" and a.difficulty == "hard":
            problems.append(f"'{a.name}' is a hard hike on wet day {a.day}; choose an easy wet-weather trail.")
    return problems


async def tour_guide_node(state: TravelAgencyState, llm: BaseChatModel) -> dict:
    req, weather = state.trip_request, state.weather
    assert req is not None and weather is not None, "Tour Guide requires the trip request and forecast"

    user_prompt = (
        f"Destination: {req.destination} (resolved as {weather.location_name})\n"
        f"Theme: {req.trip_theme}; travelers: {req.travelers}; preferences: {req.preferences or 'none'}\n"
        f"Forecast ({weather.source}, overall={weather.overall}):\n"
        f"{weather.model_dump_json(include={'days'}, indent=1)}"
    )
    feedback = ""
    for attempt in range(MAX_ATTEMPTS):
        tour = await ainvoke_structured(llm, TourPlan, SYSTEM_PROMPT, user_prompt + feedback)
        conflicts = find_weather_conflicts(tour, weather)
        if not conflicts:
            break
        feedback = "\n\nYour previous plan broke the weather rules:\n- " + "\n- ".join(conflicts)

    trace = AgentLogEntry(
        agent="tour_guide", action="plan_created",
        detail={"weather_strategy": tour.weather_strategy, "attempts": attempt + 1,
                "activities": [f"{a.day} {a.time_of_day}: {a.name} ({a.category})" for a in tour.activities]},
    )
    update: dict = {"tour_plan": tour, "trace": [trace]}
    if conflicts:
        update["errors"] = [f"Tour Guide warning: {c}" for c in conflicts]
    return update