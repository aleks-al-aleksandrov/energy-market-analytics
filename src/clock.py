"""One clock for the pipeline (ADR-0003 #20).

Every "now" in the daily path goes through `now()`, so a test (or a what-if run with EMA_NOW set) can fix the time.
Day arithmetic is done on the calendar, never by adding 24 hours: on the two clock-change days a delivery day has 23 or
25 hours, and `midnight + 24 h` lands an hour off (the bug this module fixed: 28 Mar 2027 would have become 29 Mar 01:00).
"""
from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from datetime import date, timedelta

import pandas as pd

from src.settings import SETTINGS

GATE_TZ = SETTINGS.gate.tz              # the day-ahead market's day and its 12:00 gate closure on D-1
GATE_HOUR = SETTINGS.gate.hour
_FROZEN: pd.Timestamp | None = None


def _utc(t: pd.Timestamp | str) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def now(tz: str = "UTC") -> pd.Timestamp:
    """The current time in `tz`: the frozen time in tests, EMA_NOW if set (ISO time, UTC unless it has an offset), else the clock."""
    if _FROZEN is not None:
        t = _FROZEN
    elif os.environ.get("EMA_NOW"):
        t = _utc(os.environ["EMA_NOW"])
    else:
        t = pd.Timestamp.now(tz="UTC")
    return t.tz_convert(tz)


@contextlib.contextmanager
def frozen(t: pd.Timestamp | str) -> Iterator[pd.Timestamp]:
    """Fix `now()` inside a with-block (tests)."""
    global _FROZEN
    old, _FROZEN = _FROZEN, _utc(t)
    try:
        yield _FROZEN
    finally:
        _FROZEN = old


def _as_date(day: date | str | pd.Timestamp) -> date:
    return pd.Timestamp(day).date()


def day_start(day: date | str | pd.Timestamp, tz: str = GATE_TZ) -> pd.Timestamp:
    """Local midnight that starts `day` (time zone aware)."""
    return pd.Timestamp(_as_date(day)).tz_localize(tz)


def day_bounds(day: date | str | pd.Timestamp, tz: str = GATE_TZ) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[start, end) of the local calendar day `day`, in UTC."""
    d = _as_date(day)
    return day_start(d, tz).tz_convert("UTC"), day_start(d + timedelta(days=1), tz).tz_convert("UTC")


def hours_in_day(day: date | str | pd.Timestamp, tz: str = GATE_TZ) -> int:
    start, end = day_bounds(day, tz)
    return int((end - start) / pd.Timedelta(hours=1))


def next_delivery_day(at: pd.Timestamp | None = None, tz: str = GATE_TZ) -> pd.Timestamp:
    """Tomorrow's local midnight in the market's time zone, counted on the calendar."""
    t = (at if at is not None else now()).tz_convert(tz)
    return day_start(t.date() + timedelta(days=1), tz)


def gate_closure(delivery_day: date | str | pd.Timestamp) -> pd.Timestamp:
    """12:00 Brussels time on the day before `delivery_day`, in UTC (wall-clock time, so DST days are right)."""
    d = _as_date(delivery_day) - timedelta(days=1)
    return (pd.Timestamp(d) + pd.Timedelta(hours=GATE_HOUR)).tz_localize(GATE_TZ).tz_convert("UTC")


def gate_closures(delivery_days: pd.Series) -> pd.Series:
    """Vectorised `gate_closure` for a column of delivery days (dates or strings)."""
    days = pd.to_datetime(delivery_days).dt.normalize()
    if getattr(days.dt, "tz", None) is not None:
        days = days.dt.tz_localize(None)
    return ((days - pd.Timedelta(days=1)) + pd.Timedelta(hours=GATE_HOUR)).dt.tz_localize(GATE_TZ).dt.tz_convert("UTC")


def is_live(generated_at: pd.Timestamp, delivery_day: date | str | pd.Timestamp) -> bool:
    """A forecast counts as live if it was generated before gate closure."""
    return _utc(generated_at) < gate_closure(delivery_day)
