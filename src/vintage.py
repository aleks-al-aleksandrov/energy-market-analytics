"""Input vintages: when was each input value first seen, and was it revised later?  (ADR-0001)

The raw cache keeps only the latest value of every series. That hid the 1 December 2026 failure: ENTSO-E had not yet published
the prices of 28-30 November when the forecast ran, and afterwards nothing showed that they had been missing. Every daily run
now records the inputs it could see:

    series         price_BG, price_<neighbour>, load_forecast, wind_forecast, solar_forecast
    timestamp_utc  the hour the value belongs to
    value          the value as seen
    seen_at_utc    when this run saw it
    revision       0 = first time seen; 1, 2, ... = the value changed later (a revision by the source)

Prices are tracked for the 7 days before delivery, the TSO forecasts for the delivery day. Missing values are not written, so a
late publication shows up as a first-seen time after the run that needed it. The log starts on 5 December 2026: values that
were already in the cache on the first run are stamped with that run's time.

Usage: called by predict_next_day; `python -m src.vintage` prints a summary of revisions and late values.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src import clock
from src import config as C

log = logging.getLogger("vintage")
OUT = C.REPORTS / "input_vintage.csv"
COLUMNS = ["series", "timestamp_utc", "value", "seen_at_utc", "revision"]
PRICE_DAYS = 7
FORECAST_SERIES = ("load_forecast", "wind_forecast", "solar_forecast")
TOL = 0.01                                # EUR/MWh or MW: smaller changes are rounding, not revisions


def snapshot(h: pd.DataFrame, d_start: pd.Timestamp, d_end: pd.Timestamp) -> pd.DataFrame:
    """Long table of the inputs visible now: recent prices and the delivery day's TSO forecasts (NaN dropped)."""
    parts = []
    prices = [c for c in h.columns if c.startswith("price_") and c[6:] in C.PRICE_ZONES]
    w = h.loc[(h.index >= d_start - pd.Timedelta(days=PRICE_DAYS)) & (h.index < d_start), prices]
    parts.append(w.stack().rename("value").reset_index())
    f = h.loc[(h.index >= d_start) & (h.index < d_end), [c for c in FORECAST_SERIES if c in h]]
    parts.append(f.stack().rename("value").reset_index())
    s = pd.concat(parts, ignore_index=True)
    s.columns = ["timestamp_utc", "series", "value"]
    s["timestamp_utc"] = pd.to_datetime(s["timestamp_utc"], utc=True)
    return s.dropna(subset=["value"])[["series", "timestamp_utc", "value"]]


def merge(old: pd.DataFrame, snap: pd.DataFrame, seen_at: pd.Timestamp) -> pd.DataFrame:
    """Append values never seen before (revision 0) and values that differ from their latest version (next revision)."""
    snap = snap.assign(seen_at_utc=pd.Timestamp(seen_at).tz_convert("UTC"))
    if old.empty:
        return snap.assign(revision=0)[COLUMNS]
    latest = old.sort_values("revision").drop_duplicates(["series", "timestamp_utc"], keep="last")
    m = snap.merge(latest[["series", "timestamp_utc", "value", "revision"]], on=["series", "timestamp_utc"], how="left",
                   suffixes=("", "_old"))
    new = m["value_old"].isna()
    changed = ~new & ((m["value"] - m["value_old"]).abs() > TOL)
    add = m[new | changed].copy()
    add["revision"] = np.where(add["value_old"].isna(), 0, add["revision"].fillna(-1) + 1).astype(int)
    return pd.concat([old, add[COLUMNS]], ignore_index=True)


def read() -> pd.DataFrame:
    if not OUT.exists():
        return pd.DataFrame(columns=COLUMNS)
    d = pd.read_csv(OUT)
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"], utc=True)
    d["seen_at_utc"] = pd.to_datetime(d["seen_at_utc"], utc=True)
    return d


def record(h: pd.DataFrame, d_start: pd.Timestamp, d_end: pd.Timestamp, seen_at: pd.Timestamp | None = None) -> dict:
    seen_at = seen_at or clock.now()
    old = read()
    out = merge(old, snapshot(h, d_start, d_end), seen_at)
    added = out.iloc[len(old):]
    out.sort_values(["series", "timestamp_utc", "revision"]).round({"value": 3}).to_csv(OUT, index=False)
    res = {"new": int((added["revision"] == 0).sum()), "revised": int((added["revision"] > 0).sum())}
    log.info("input vintage: %d new values, %d revisions", res["new"], res["revised"])
    return res


def summary(d: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per series: values tracked, revisions, and how late prices were first seen (hours after the hour they belong to)."""
    d = read() if d is None else d
    if d.empty:
        return pd.DataFrame()
    first = d[d["revision"] == 0]
    lag = (first["seen_at_utc"] - first["timestamp_utc"]).dt.total_seconds() / 3600
    return pd.DataFrame({"values": first.groupby("series").size(), "revisions": d[d["revision"] > 0].groupby("series").size(),
                         "median_first_seen_lag_h": lag.groupby(first["series"]).median().round(1)}).fillna(0)


if __name__ == "__main__":
    print(summary().to_string())
