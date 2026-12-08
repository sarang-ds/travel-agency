"""Subordinate 3 - Packer: packing list driven by BOTH the forecast and the chosen activities."""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from travel_agency.llm import ainvoke_structured, invoke_structured
from travel_agency.schemas import AgentLogEntry, PackingItem, PackingList, TourPlan, WeatherForecast
from travel_agency.state import TravelAgencyState

SYSTEM_PROMPT = """You are a meticulous travel packer. Produce a packing list for the trip.
Every item must have a concrete `reason` that references the forecast (temperatures, rain) and/or
named activities, `driven_by` must say whether weather, activity or general needs drove it, and
`related_activities` must list the exact activity names it supports. Use the activities' gear_hints.
Scale clothing quantities to the number of days. Do not include items unrelated to this trip."""


def ensure_essentials(packing: PackingList, weather: WeatherForecast, tour: TourPlan) -> PackingList:
    """Guarantee weather/activity-critical items even if the LLM forgot them."""
    extra: list[PackingItem] = []
    hikes = [a.name for a in tour.activities if a.category == "hike"]
    wet_days = [d.day.isoformat() for d in weather.days if d.is_wet]

    if wet_days and not packing.has_item("rain jacket", "raincoat", "poncho", "rain shell"):
        extra.append(PackingItem(name="Waterproof rain jacket", category="rain_gear",
                                 reason=f"Rain expected on {', '.join(wet_days)}.", driven_by=["weather"]))
    if wet_days and not packing.has_item("dry bag", "rain cover", "ziploc"):
        extra.append(PackingItem(name="Dry bag / backpack rain cover", category="rain_gear",
                                 reason="Keep electronics and documents dry.", driven_by=["weather"]))
    if weather.min_temp_c <= 15 and not packing.has_item("fleece", "jacket", "sweater", "thermal"):
        extra.append(PackingItem(name="Warm fleece or light jacket", category="clothing",
                                 reason=f"Lows down to {weather.min_temp_c:.0f}°C.", driven_by=["weather"]))
    if weather.max_temp_c >= 28 and not packing.has_item("sunscreen"):
        extra.append(PackingItem(name="Sunscreen SPF 30+", category="health",
                                 reason=f"Highs up to {weather.max_temp_c:.0f}°C.", driven_by=["weather"]))
    if hikes and not packing.has_item("hiking shoe", "hiking boot", "trail shoe"):
        extra.append(PackingItem(name="Hiking shoes with good grip", category="footwear",
                                 reason="Needed for the planned hikes.", driven_by=["activity"],
                                 related_activities=hikes))
    if hikes and not packing.has_item("water bottle", "hydration"):
        extra.append(PackingItem(name="Reusable water bottle (1L+)", category="food_water",
                                 reason="Hydration on trails.", driven_by=["activity"], related_activities=hikes))
    if not extra:
        return packing
    return PackingList(items=[*packing.items, *extra],
                       notes=[*packing.notes, f"Supervisor guardrail added {len(extra)} essential item(s)."])


async def packer_node(state: TravelAgencyState, llm: BaseChatModel) -> dict:
    req, weather, tour = state.trip_request, state.weather, state.tour_plan
    assert req and weather and tour, "Packer requires request, forecast and tour plan"

    user_prompt = (
        f"Trip: {req.destination}, {req.start_date} to {req.end_date} ({len(req.trip_days)} day(s)), "
        f"{req.travelers} traveler(s).\n"
        f"Forecast (overall={weather.overall}):\n{weather.model_dump_json(include={'days'}, indent=1)}\n"
        f"Activities:\n{tour.model_dump_json(include={'activities'}, indent=1)}"
    )
    packing = ensure_essentials(await ainvoke_structured(llm, PackingList, SYSTEM_PROMPT, user_prompt), weather, tour)
    return {
        "packing_list": packing,
        "trace": [AgentLogEntry(agent="packer", action="packing_list_created",
                                detail={"item_count": len(packing.items),
                                        "essentials": [i.name for i in packing.items if i.essential]})],
    }