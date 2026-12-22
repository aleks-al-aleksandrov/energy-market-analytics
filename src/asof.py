"""As-of view of the inputs (ADR-0003 #18): what did the pipeline know at time T?

The raw cache keeps only the latest value of every series, so a back-test on it quietly uses revisions and late
publications the live run never saw. reports/input_vintage.csv (src/vintage.py) records when each tracked value was first
seen and every later revision. This module reads it back as of any moment:

    asof.view("2026-12-05 08:00")                 # wide table: the latest value seen by then, per series and hour
    asof.replay(h, "2026-12-05 08:00")            # h with the tracked window replaced by what was visible then
    asof.late(deadline_hours=0)                   # values first seen after the hour they belong to (late publications)

Only the tracked window is covered: prices of the 7 days before delivery and the delivery day's TSO forecasts from 5 Dec 2026,
the delivery day's other inputs (weather, capacities, fuels, regional forecasts) from the first run with B1 (Dec 2026).
"""
from __future__ import annotations

import pandas as pd

from src import vintage


def _ts(t: str | pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def view(as_of: str | pd.Timestamp, vintages: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hour x series table of the latest value seen at or before `as_of` (hours never seen by then are absent)."""
    d = vintage.read() if vintages is None else vintages
    if d.empty:
        return pd.DataFrame()
    d = d[pd.to_datetime(d["seen_at_utc"], utc=True) <= _ts(as_of)]
    if d.empty:
        return pd.DataFrame()
    latest = d.sort_values(["seen_at_utc", "revision"]).drop_duplicates(["series", "timestamp_utc"], keep="last")
    out = latest.pivot(index="timestamp_utc", columns="series", values="value").sort_index()
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index, utc=True), name="timestamp_utc")
    out.columns.name = None
    return out


def replay(h: pd.DataFrame, as_of: str | pd.Timestamp, vintages: pd.DataFrame | None = None) -> pd.DataFrame:
    """`h` (hourly frame, UTC index) with every tracked (series, hour) the log covers set to its value as of `as_of`; hours
    the log covers but that were not visible yet become NaN. Hours and series outside the log are left as they are."""
    d = vintage.read() if vintages is None else vintages
    if d.empty:
        return h.copy()
    out = h.copy()
    seen = view(as_of, d)
    covered = d.assign(timestamp_utc=pd.to_datetime(d["timestamp_utc"], utc=True)).groupby("series")["timestamp_utc"].agg(set)
    for series, hours in covered.items():
        if series not in out:
            continue
        idx = out.index.intersection(pd.DatetimeIndex(sorted(hours)))
        vals = seen[series].reindex(idx) if series in seen else pd.Series(float("nan"), index=idx)
        out.loc[idx, series] = vals.to_numpy()
    return out


def late(vintages: pd.DataFrame | None = None, deadline_hours: float = 0.0) -> pd.DataFrame:
    """Values first seen more than `deadline_hours` after the hour they belong to, with how late they were."""
    d = vintage.read() if vintages is None else vintages
    if d.empty:
        return pd.DataFrame(columns=["series", "timestamp_utc", "seen_at_utc", "hours_late"])
    first = d[d["revision"] == 0].copy()
    first["hours_late"] = (pd.to_datetime(first["seen_at_utc"], utc=True)
                           - pd.to_datetime(first["timestamp_utc"], utc=True)).dt.total_seconds() / 3600
    return first.loc[first["hours_late"] > deadline_hours, ["series", "timestamp_utc", "seen_at_utc", "hours_late"]]
