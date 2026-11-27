"""Deterministic date anchors so the LLM never has to do calendar arithmetic."""
from __future__ import annotations

from datetime import date, timedelta


def upcoming_weekend(today: date) -> tuple[date, date]:
    """Saturday-Sunday of this week (today if it is already the weekend)."""
    if today.weekday() == 6:
        return today, today
    saturday = today + timedelta(days=5 - today.weekday())
    return saturday, saturday + timedelta(days=1)


def next_week_weekend(today: date) -> tuple[date, date]:
    """Saturday-Sunday of the following calendar week (Mon-Sun weeks)."""
    next_monday = today + timedelta(days=7 - today.weekday())
    saturday = next_monday + timedelta(days=5)
    return saturday, saturday + timedelta(days=1)