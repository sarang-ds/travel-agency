"""Supervisor (orchestrator): parses the request, routes subordinates in dependency order,
aggregates their outputs into a validated TravelPlan and persists it to SQL."""
from __future__ import annotations

import logging
from collections.abc import Callable

from langchain_core.language_models import BaseChatModel
from pydantic import ValidationError

from travel_agency.dates import next_week_weekend, upcoming_weekend
from travel_agency.llm import ainvoke_structured
from travel_agency.schemas import AgentLogEntry, RouteDecision, TravelPlan, TripRequest
from travel_agency.state import TravelAgencyState

logger = logging.getLogger(__name__)

SavePlanFn = Callable[[TravelPlan, list[AgentLogEntry]], str]

INTAKE_PROMPT = """You are the supervisor of an AI travel agency. Extract a structured trip request.
Rules:
- `geocode_query` must be ONE real town/city name a geocoder understands. Expand acronyms
  (e.g. MMR = Mumbai Metropolitan Region). If the user wants "the mountains" near a region, pick the
  most popular hill destination near it (for MMR: Lonavala, Matheran or Karjat) and say so in `destination`.
- `country_code`: ISO 3166-1 alpha-2 code of the destination's country (e.g. "IN" for India). Always set it.
  For a region/state such as Goa, `geocode_query` must be a real town inside it (e.g. "Calangute"), not the region name.
- `geocode_fallbacks`: alternate spellings plus the nearest major city (e.g. ["Lonavla", "Pune", "Mumbai"]).
- Use ONLY the date anchors provided; "this weekend" = THIS_WEEKEND, "next week"/"next weekend" =
  NEXT_WEEK_WEEKEND, "weekend trip" with no other hint = THIS_WEEKEND. Never pick past dates.
- `origin_city`/`origin_iata`/`destination_iata`: only if the user says where they travel from or asks about flights;
  set `wants_flights=true` only when flights are requested. `budget_inr` only if a budget is stated.
- `preferences` only lists wishes the user actually stated."""


async def parse_trip_request(state: TravelAgencyState, llm: BaseChatModel) -> TripRequest:
    this_sat, this_sun = upcoming_weekend(state.today)
    next_sat, next_sun = next_week_weekend(state.today)
    anchors = (
        f"TODAY={state.today.isoformat()} ({state.today:%A})\n"
        f"THIS_WEEKEND={this_sat.isoformat()}..{this_sun.isoformat()}\n"
        f"NEXT_WEEK_WEEKEND={next_sat.isoformat()}..{next_sun.isoformat()}"
    )
    req = await ainvoke_structured(llm, TripRequest, INTAKE_PROMPT, f"{anchors}\n\nUser request: {state.user_query}")
    if req.start_date < state.today:
        req = req.model_copy(update={"start_date": this_sat, "end_date": this_sun})
    return req


def decide_next(state: TravelAgencyState) -> RouteDecision:
    """Dependency order: weather -> tour guide (needs weather) -> packer (needs both) -> finalize."""
    if state.fatal_error:
        return RouteDecision(next="__end__", reason=f"Stopping: {state.fatal_error}")
    if state.weather is None:
        return RouteDecision(next="weather_forecaster", reason="Forecast needed before planning.")
    if state.travel_options is None:
        return RouteDecision(next="travel_options", reason="Fetch real hotels/flights via MakeMyTrip MCP.")
    if state.tour_plan is None:
        return RouteDecision(next="tour_guide", reason="Forecast ready; activities can be weather-aware.")
    if state.packing_list is None:
        return RouteDecision(next="packer", reason="Forecast and activities ready; build packing list.")
    if state.final_plan is None:
        return RouteDecision(next="finalize", reason="All subordinates done; aggregate and persist.")
    return RouteDecision(next="__end__", reason="Plan complete.")


async def supervisor_node(state: TravelAgencyState, llm: BaseChatModel) -> dict:
    update: dict = {"trace": []}
    if state.trip_request is None:
        try:
            req = await parse_trip_request(state, llm)
        except (ValueError, ValidationError) as exc:
            msg = f"Could not understand the trip request: {exc}"
            return {"fatal_error": msg, "errors": [msg], "next_agent": "__end__",
                    "trace": [AgentLogEntry(agent="supervisor", action="intake_failed", detail={"error": str(exc)})]}
        update["trip_request"] = req
        update["trace"].append(AgentLogEntry(agent="supervisor", action="parsed_request",
                                             detail=req.model_dump(mode="json")))
        state = state.model_copy(update={"trip_request": req})

    decision = decide_next(state)
    update["next_agent"] = decision.next
    update["trace"].append(AgentLogEntry(agent="supervisor", action=f"route -> {decision.next}",
                                         detail={"reason": decision.reason}))
    return update


def route_from_supervisor(state: TravelAgencyState) -> str:
    return state.next_agent or "__end__"


TIME_OF_DAY_ORDER = ["morning", "afternoon", "evening"]


def _flight_line(f) -> str:
    stops = "non-stop" if f.stops == 0 else f"{f.stops} stop(s)"
    return (f"- ✈ **{f.airline} {f.flight_number or ''}**".rstrip() + f" — {f.origin_iata} → {f.destination_iata}, "
            f"{f.departure:%a %d %b %H:%M} → {f.arrival:%H:%M}, {stops}, ₹{f.price_inr:,.0f}")


def render_markdown(plan: TravelPlan) -> str:
    r, w = plan.request, plan.weather
    trip_days = r.trip_days
    lines = [f"# Trip plan: {r.destination}", "",
             "## 📍 Destination",
             f"- **Destination:** {r.destination}",
             f"- **Resolved location:** {w.location_name}",
             f"- **Dates:** {r.start_date:%a %d %b %Y} → {r.end_date:%a %d %b %Y} ({len(trip_days)} day(s))",
             f"- **Travellers:** {r.travelers}",
             f"- **Preferences:** {', '.join(r.preferences) or 'None stated'}",
             f"- **Overall weather:** {w.overall} (source: {w.source})",
             "", "## 🌦 Weather"]
    for d in w.days:
        rain = f"{d.precipitation_mm:.1f} mm" + (f", {d.precipitation_probability_pct}% chance" if d.precipitation_probability_pct is not None else "")
        lines.append(f"- **{d.day:%a %d %b}:** {d.description}, {d.temp_min_c:.0f}–{d.temp_max_c:.0f}°C, rain {rain}")

    lines += ["", "## 🗓 Itinerary", f"_{plan.tour.weather_strategy}_"]
    for n, day in enumerate(trip_days, start=1):
        day_forecast = w.for_day(day)
        heading = f"### Day {n} — {day:%a %d %b}" + (f" ({day_forecast.description}, {day_forecast.temp_min_c:.0f}–{day_forecast.temp_max_c:.0f}°C)" if day_forecast else "")
        lines += ["", heading]
        todays = sorted((a for a in plan.tour.activities if a.day == day), key=lambda a: TIME_OF_DAY_ORDER.index(a.time_of_day))
        for a in todays:
            tag = " (indoor/covered)" if a.indoor_or_covered else ""
            diff = f", {a.difficulty}" if a.difficulty else ""
            lines.append(f"- **{a.time_of_day.title()} — {a.name}** [{a.category}{diff}]{tag}: {a.description} "
                         f"_Why: {a.weather_rationale}_")
        if not todays:
            lines.append("- No activities planned.")

    opts, c = plan.travel_options, plan.travel_choice
    if opts and (r.wants_hotels or r.wants_flights):
        lines += ["", "## 🏨 Hotels"]
        if opts.hotels:
            for h in opts.hotels[:5]:
                pick = " ⭐ recommended" if c and c.recommended_hotel == h.name else ""
                total = f", ₹{h.total_price_inr:,.0f} total" if h.total_price_inr else ""
                lines.append(f"- **{h.name}**{pick} — ₹{h.price_per_night_inr:,.0f}/night{total}")
        else:
            lines.append("- No hotel results were found.")
    if opts and r.wants_flights:
        lines += ["", "## ✈ Flights", "", "### Outbound"]
        lines += [_flight_line(f) for f in opts.outbound_flights[:5]] or ["- No outbound flights found."]
        lines += ["", "### Return"]
        lines += [_flight_line(f) for f in opts.return_flights[:5]] or ["- No return flights found."]
    if c and c.rationale:
        lines += ["", f"**Why these picks:** {c.rationale}"]
    if opts and opts.warnings:
        lines += [""] + [f"> ⚠ {x}" for x in opts.warnings]

    lines += ["", "## 🎒 Packing list"]
    by_category: dict[str, list] = {}
    for i in sorted(plan.packing.items, key=lambda i: (i.category, not i.essential)):
        by_category.setdefault(i.category, []).append(i)
    for category, items in by_category.items():
        lines += ["", f"### {category.replace('_', ' ').title()}"]
        lines += [f"- {i.name} ×{i.quantity}{'' if i.essential else ' (optional)'} — {i.reason}" for i in items]
    lines += [""] + [f"> {n}" for n in plan.packing.notes]
    return "\n".join(lines)


def finalize_node(state: TravelAgencyState, save_plan: SavePlanFn) -> dict:
    assert state.trip_request and state.weather and state.tour_plan and state.packing_list
    plan = TravelPlan(user_query=state.user_query, request=state.trip_request, weather=state.weather,
                      tour=state.tour_plan, packing=state.packing_list, travel_options=state.travel_options,
                      travel_choice=state.travel_choice, summary_markdown="")
    plan = plan.model_copy(update={"summary_markdown": render_markdown(plan)})

    entry = AgentLogEntry(agent="supervisor", action="finalized_plan", detail={"plan_id": plan.plan_id})
    update: dict = {"final_plan": plan, "next_agent": "__end__"}
    try:
        save_plan(plan, [*state.trace, entry])
        update["saved"] = True
        save_entry = AgentLogEntry(agent="supervisor", action="persisted_plan", detail={"plan_id": plan.plan_id})
    except Exception as exc:  # persistence must never discard a finished plan
        logger.exception("Saving plan failed")
        update["errors"] = [f"Plan was created but could not be saved: {exc}"]
        save_entry = AgentLogEntry(agent="supervisor", action="persist_failed", detail={"error": str(exc)})
    update["trace"] = [entry, save_entry]
    return update