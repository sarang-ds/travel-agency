from __future__ import annotations

import logging
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import JSON, Date, DateTime, ForeignKey, Integer, String, Text, create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from travel_agency.schemas import AgentLogEntry, TravelPlan

load_dotenv()

logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{Path(__file__).parent / 'travel_agency.db'}")


class DatabaseError(Exception):
    pass


class Base(DeclarativeBase):
    pass


class TravelPlanRecord(Base):
    __tablename__ = "travel_plans"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    user_query: Mapped[str] = mapped_column(Text)
    destination: Mapped[str] = mapped_column(String(200))
    location_name: Mapped[str] = mapped_column(String(200))
    start_date: Mapped[date] = mapped_column(Date)
    end_date: Mapped[date] = mapped_column(Date)
    weather_source: Mapped[str] = mapped_column(String(32))
    weather_overall: Mapped[str] = mapped_column(String(8))
    summary_markdown: Mapped[str] = mapped_column(Text)
    plan_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    agent_trace: Mapped[list[dict[str, Any]]] = mapped_column(JSON)

    activities: Mapped[list["ActivityRecord"]] = relationship(back_populates="plan", cascade="all, delete-orphan")
    packing_items: Mapped[list["PackingItemRecord"]] = relationship(back_populates="plan", cascade="all, delete-orphan")


class ActivityRecord(Base):
    __tablename__ = "plan_activities"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    plan_id: Mapped[str] = mapped_column(ForeignKey("travel_plans.id", ondelete="CASCADE"), index=True)
    day: Mapped[date] = mapped_column(Date)
    time_of_day: Mapped[str] = mapped_column(String(16))
    category: Mapped[str] = mapped_column(String(16))
    name: Mapped[str] = mapped_column(String(200))
    indoor_or_covered: Mapped[bool]
    difficulty: Mapped[str | None] = mapped_column(String(16))

    plan: Mapped[TravelPlanRecord] = relationship(back_populates="activities")


class PackingItemRecord(Base):
    __tablename__ = "packing_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    plan_id: Mapped[str] = mapped_column(ForeignKey("travel_plans.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(32))
    quantity: Mapped[int]
    essential: Mapped[bool]
    reason: Mapped[str] = mapped_column(Text)

    plan: Mapped[TravelPlanRecord] = relationship(back_populates="packing_items")


_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def _get_sessionmaker() -> sessionmaker[Session]:
    global _engine, _SessionLocal
    if _SessionLocal is None:
        # FastAPI runs sync handlers in a threadpool, so SQLite must allow cross-thread use.
        connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
        _engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    return _SessionLocal


def init_db() -> None:
    """Create tables if they do not exist (idempotent)."""
    try:
        _get_sessionmaker()
        Base.metadata.create_all(_engine)
    except SQLAlchemyError as exc:
        raise DatabaseError(f"Could not initialise database at {DATABASE_URL}: {exc}") from exc


def save_travel_plan(plan: TravelPlan, trace: list[AgentLogEntry]) -> str:
    """Persist a validated plan (+ normalised activities/packing rows) and return its id."""
    record = TravelPlanRecord(
        id=plan.plan_id,
        created_at=plan.created_at,
        user_query=plan.user_query,
        destination=plan.request.destination,
        location_name=plan.weather.location_name,
        start_date=plan.request.start_date,
        end_date=plan.request.end_date,
        weather_source=plan.weather.source,
        weather_overall=plan.weather.overall,
        summary_markdown=plan.summary_markdown,
        plan_json=plan.model_dump(mode="json"),
        agent_trace=[e.model_dump(mode="json") for e in trace],
        activities=[
            ActivityRecord(day=a.day, time_of_day=a.time_of_day, category=a.category, name=a.name,
                           indoor_or_covered=a.indoor_or_covered, difficulty=a.difficulty)
            for a in plan.tour.activities
        ],
        packing_items=[
            PackingItemRecord(name=i.name, category=i.category, quantity=i.quantity,
                              essential=i.essential, reason=i.reason)
            for i in plan.packing.items
        ],
    )
    try:
        with _get_sessionmaker().begin() as session:
            session.add(record)
    except SQLAlchemyError as exc:
        raise DatabaseError(f"Failed to save travel plan: {exc}") from exc
    return plan.plan_id


def get_recent_plans(limit: int = 20) -> list[dict[str, Any]]:
    """Newest-first plan summaries."""
    try:
        with _get_sessionmaker()() as session:
            rows = session.scalars(
                select(TravelPlanRecord).order_by(TravelPlanRecord.created_at.desc()).limit(limit)
            ).all()
    except SQLAlchemyError as exc:
        raise DatabaseError(f"Failed to read travel plans: {exc}") from exc
    return [
        {"plan_id": r.id, "created_at": r.created_at.isoformat(), "user_query": r.user_query,
         "destination": r.destination, "start_date": r.start_date.isoformat(),
         "end_date": r.end_date.isoformat(), "weather_overall": r.weather_overall}
        for r in rows
    ]


def get_plan(plan_id: str) -> TravelPlan | None:
    try:
        with _get_sessionmaker()() as session:
            row = session.get(TravelPlanRecord, plan_id)
    except SQLAlchemyError as exc:
        raise DatabaseError(f"Failed to read travel plan {plan_id}: {exc}") from exc
    return TravelPlan.model_validate(row.plan_json) if row else None