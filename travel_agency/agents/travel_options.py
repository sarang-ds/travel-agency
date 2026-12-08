from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from travel_agency.llm import ainvoke_structured
from travel_agency.schemas import AgentLogEntry, TravelOptions, TravelOptionsShortlist
from travel_agency.state import TravelAgencyState
from travel_agency.tools import mmt_mcp

SYSTEM_PROMPT = """You are a travel booking analyst. Choose ONE hotel and (if provided) one outbound and one
return flight FROM THE GIVEN LISTS ONLY. Never invent options. Respect the budget and preferences, prefer free
cancellation and good guest ratings, and consider the weather (e.g. covered transfer, rain days)."""


async def travel_options_node(state: TravelAgencyState, llm: BaseChatModel) -> dict:
    req, weather = state.trip_request, state.weather
    assert req and weather, "Travel Options requires the trip request and forecast"

    try:
        options = await mmt_mcp.search_travel_options(
            llm=llm, destination=req.geocode_query, start=req.start_date, end=req.end_date, travelers=req.travelers,
            origin_iata=req.origin_iata, destination_iata=req.destination_iata, origin_city=req.origin_city,
            want_hotels=req.wants_hotels, want_flights=req.wants_flights,
        )
    except mmt_mcp.MCPUnavailable as exc:
        # Non-fatal: the trip plan is still useful without bookings.
        return {"travel_options": TravelOptions(warnings=[str(exc)]),
                "errors": [f"Travel Options unavailable: {exc}"],
                "trace": [AgentLogEntry(agent="travel_options", action="mcp_unavailable", detail={"error": str(exc)})]}

    choice = None
    if options.hotels or options.outbound_flights:
        try:
            choice = await ainvoke_structured(
                llm, TravelOptionsShortlist, SYSTEM_PROMPT,
                f"Budget INR: {req.budget_inr or 'not stated'}; preferences: {req.preferences or 'none'}; "
                f"weather overall: {weather.overall}\n{options.model_dump_json(indent=1)}",
            )
        except ValueError as exc:  # recommendations are optional; keep the plan
            options.warnings.append(f"Could not shortlist options: {exc}")
    return {
        "travel_options": options, "travel_choice": choice,
        "trace": [AgentLogEntry(agent="travel_options", action="options_fetched",
                                detail={"hotels": len(options.hotels), "outbound": len(options.outbound_flights),
                                        "return": len(options.return_flights), "warnings": options.warnings})],
    }