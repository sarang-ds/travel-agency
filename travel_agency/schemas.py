"""Pydantic contracts shared by every agent, the LangGraph state, the API and the DB layer."""
from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, computed_field, field_validator, model_validator

MAX_TRIP_DAYS = 14
WET_PRECIP_MM = 2.0
WET_PRECIP_PROBABILITY = 60

AgentName = Literal["supervisor", "weather_forecaster", "tour_guide", "packer"]
RouteTarget = Literal["weather_forecaster", "tour_guide", "packer", "finalize", "__end__"]
SkyCondition = Literal["clear", "cloudy", "fog", "drizzle", "rain", "snow", "thunderstorm", "unknown"]
ActivityCategory = Literal["hike", "restaurant", "sight"]
PackingCategory = Literal[
    "clothing", "footwear", "rain_gear", "hiking_gear", "toiletries",
    "health", "documents", "electronics", "food_water", "misc",
]


# --------------------------------------------------------------------------- #
# Supervisor intake
# --------------------------------------------------------------------------- #
class TripRequest(BaseModel):
    """Structured interpretation of the user's free-text request."""

    destination: str = Field(description="Destination as the user means it, e.g. 'Lonavala hills near Mumbai (MMR)'.")
    geocode_query: str = Field(description="ONE real town/city name a geocoder can resolve, e.g. 'Lonavala'. Never an acronym.")
    geocode_fallbacks: list[str] = Field(
        default_factory=list, max_length=4,
        description="Alternate spellings and the nearest major city, e.g. ['Lonavla', 'Pune', 'Mumbai'].",
    )
    trip_theme: str = Field(default="general", description="e.g. 'mountains', 'beach', 'city'.")
    start_date: date = Field(description="First day of the trip (ISO date).")
    end_date: date = Field(description="Last day of the trip (ISO date).")
    travelers: int = Field(default=1, ge=1, le=20)
    preferences: list[str] = Field(default_factory=list, description="Explicit wishes, e.g. 'vegetarian', 'easy hikes'.")

    @model_validator(mode="after")
    def _check_dates(self) -> "TripRequest":
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        if (self.end_date - self.start_date).days >= MAX_TRIP_DAYS:
            raise ValueError(f"trips longer than {MAX_TRIP_DAYS} days are not supported")
        return self

    @property
    def trip_days(self) -> list[date]:
        return [date.fromordinal(o) for o in range(self.start_date.toordinal(), self.end_date.toordinal() + 1)]


# --------------------------------------------------------------------------- #
# Subordinate 1: Weather Forecaster
# --------------------------------------------------------------------------- #
class DailyForecast(BaseModel):
    day: date
    condition: SkyCondition
    description: str
    temp_min_c: float
    temp_max_c: float
    precipitation_mm: float = Field(ge=0)
    precipitation_probability_pct: int | None = Field(default=None, ge=0, le=100)
    wind_speed_max_kmh: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_temps(self) -> "DailyForecast":
        if self.temp_min_c > self.temp_max_c:
            raise ValueError("temp_min_c must be <= temp_max_c")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_wet(self) -> bool:
        return (
            self.condition in ("drizzle", "rain", "thunderstorm", "snow")
            or self.precipitation_mm >= WET_PRECIP_MM
            or (self.precipitation_probability_pct or 0) >= WET_PRECIP_PROBABILITY
        )


class WeatherForecast(BaseModel):
    location_name: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    timezone: str = "auto"
    source: Literal["open-meteo", "seasonal-estimate"]
    days: list[DailyForecast] = Field(min_length=1)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def overall(self) -> Literal["wet", "mixed", "dry"]:
        wet = sum(d.is_wet for d in self.days)
        return "wet" if wet == len(self.days) else "dry" if wet == 0 else "mixed"

    @property
    def min_temp_c(self) -> float:
        return min(d.temp_min_c for d in self.days)

    @property
    def max_temp_c(self) -> float:
        return max(d.temp_max_c for d in self.days)

    def for_day(self, day: date) -> DailyForecast | None:
        return next((d for d in self.days if d.day == day), None)


class SeasonalEstimate(BaseModel):
    """LLM fallback output when the live forecast is unavailable (e.g. > 16 days ahead)."""

    days: list[DailyForecast] = Field(min_length=1)


# --------------------------------------------------------------------------- #
# Subordinate 2: Tour Guide
# --------------------------------------------------------------------------- #
class Activity(BaseModel):
    name: str
    category: ActivityCategory
    day: date
    time_of_day: Literal["morning", "afternoon", "evening"]
    description: str
    indoor_or_covered: bool = Field(description="True if the activity is indoors or sheltered from rain.")
    difficulty: Literal["easy", "moderate", "hard"] | None = Field(default=None, description="Required for hikes.")
    duration_hours: float = Field(gt=0, le=12)
    weather_rationale: str = Field(description="Why this fits the forecast for that specific day.")
    gear_hints: list[str] = Field(default_factory=list, description="Gear this activity needs, for the Packer.")

    @model_validator(mode="after")
    def _hike_needs_difficulty(self) -> "Activity":
        if self.category == "hike" and self.difficulty is None:
            raise ValueError(f"hike '{self.name}' must declare a difficulty")
        return self


class TourPlan(BaseModel):
    weather_strategy: str = Field(description="One or two sentences on how the forecast shaped the plan.")
    activities: list[Activity] = Field(min_length=3)

    @model_validator(mode="after")
    def _covers_all_categories(self) -> "TourPlan":
        missing = {"hike", "restaurant", "sight"} - {a.category for a in self.activities}
        if missing:
            raise ValueError(f"plan must include at least one of each category; missing {sorted(missing)}")
        return self


# --------------------------------------------------------------------------- #
# Subordinate 3: Packer
# --------------------------------------------------------------------------- #
class PackingItem(BaseModel):
    name: str
    category: PackingCategory
    quantity: int = Field(default=1, ge=1, le=50)
    essential: bool = True
    reason: str
    driven_by: list[Literal["weather", "activity", "general"]] = Field(min_length=1)
    related_activities: list[str] = Field(default_factory=list)


class PackingList(BaseModel):
    items: list[PackingItem] = Field(min_length=1)
    notes: list[str] = Field(default_factory=list)

    @field_validator("items")
    @classmethod
    def _dedupe(cls, items: list[PackingItem]) -> list[PackingItem]:
        seen: dict[str, PackingItem] = {}
        for item in items:
            seen.setdefault(item.name.strip().lower(), item)
        return list(seen.values())

    def has_item(self, *keywords: str) -> bool:
        return any(k in i.name.lower() for i in self.items for k in keywords)


# --------------------------------------------------------------------------- #
# Supervisor bookkeeping + final result
# --------------------------------------------------------------------------- #
class AgentLogEntry(BaseModel):
    agent: AgentName
    action: str
    detail: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RouteDecision(BaseModel):
    next: RouteTarget
    reason: str


class TravelPlan(BaseModel):
    plan_id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    user_query: str
    request: TripRequest
    weather: WeatherForecast
    tour: TourPlan
    packing: PackingList
    summary_markdown: str
