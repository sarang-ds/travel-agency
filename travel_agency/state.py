"""LangGraph state. Pydantic validates every node update; `trace`/`errors` are append-only."""
from __future__ import annotations

import operator
from datetime import date
from typing import Annotated

from pydantic import BaseModel, Field

from travel_agency.schemas import (
    AgentLogEntry, PackingList, RouteTarget, TourPlan, TravelOptions, TravelOptionsShortlist,
    TravelPlan, TripRequest, WeatherForecast,
)

class TravelAgencyState(BaseModel):
    user_query: str
    today: date
    trip_request: TripRequest | None = None
    weather: WeatherForecast | None = None
    travel_options: TravelOptions | None = None
    travel_choice: TravelOptionsShortlist | None = None
    tour_plan: TourPlan | None = None
    packing_list: PackingList | None = None
    final_plan: TravelPlan | None = None
    saved: bool = False
    next_agent: RouteTarget | None = None
    fatal_error: str | None = None
    trace: Annotated[list[AgentLogEntry], operator.add] = Field(default_factory=list)
    errors: Annotated[list[str], operator.add] = Field(default_factory=list)