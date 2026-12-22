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

B1 (10 Dec 2026): every other model input for the delivery day is recorded too: the weather forecast (wfc_*), the
interconnector capacities (ntc_*), fuel and gas prices (fuel_*), the neighbours' TSO forecasts (reg_*) and the weather-proxy
flag. Weather revises with every model run, so these go to one Parquet file per delivery day (reports/vintage/D.parquet,
about 3 MB a year against 25 MB as CSV), append-only in git. read() returns both, so src/asof.py replays a live day exactly.

Usage: called by predict_next_day; `python -m src.vintage` prints a summary of revisions and late values.
"""
from __future__ import annotations

import logging
from pathlib import Path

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
EXTRA_PREFIXES = ("wfc_", "ntc_", "fuel_", "reg_")
EXTRA_SERIES = ("weather_fc_is_proxy",)
EXTRA_DIR = "vintage"                      # in C.REPORTS, resolved at call time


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


def snapshot_extra(h: pd.DataFrame, d_start: pd.Timestamp, d_end: pd.Timestamp) -> pd.DataFrame:
    """Long table of the delivery day's other model inputs as visible now (B1; NaN dropped)."""
    cols = [c for c in h.columns if c.startswith(EXTRA_PREFIXES) or c in EXTRA_SERIES]
    f = h.loc[(h.index >= d_start) & (h.index < d_end), cols].astype(float)
    s = f.stack().rename("value").reset_index()
    s.columns = ["timestamp_utc", "series", "value"]
    s["timestamp_utc"] = pd.to_datetime(s["timestamp_utc"], utc=True)
    return s.dropna(subset=["value"])[["series", "timestamp_utc", "value"]]


def _extra_path(d_start: pd.Timestamp) -> Path:
    day = pd.Timestamp(d_start).tz_convert("Europe/Brussels").date()
    return C.REPORTS / EXTRA_DIR / f"{day}.parquet"


def _read_extra(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"], utc=True)
    d["seen_at_utc"] = pd.to_datetime(d["seen_at_utc"], utc=True)
    return d[COLUMNS]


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


def _read_csv() -> pd.DataFrame:
    if not OUT.exists():
        return pd.DataFrame(columns=COLUMNS)
    d = pd.read_csv(OUT)
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"], utc=True)
    d["seen_at_utc"] = pd.to_datetime(d["seen_at_utc"], utc=True)
    return d


def read() -> pd.DataFrame:
    """Every recorded vintage: the CSV (prices, TSO forecasts) and the per-day Parquet files (the other inputs, B1)."""
    parts = [_read_csv()] + [_read_extra(p) for p in sorted((C.REPORTS / EXTRA_DIR).glob("*.parquet"))]
    parts = [x for x in parts if len(x)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)


def record(h: pd.DataFrame, d_start: pd.Timestamp, d_end: pd.Timestamp, seen_at: pd.Timestamp | None = None) -> dict:
    seen_at = seen_at or clock.now()
    old = _read_csv()
    out = merge(old, snapshot(h, d_start, d_end), seen_at)
    added = out.iloc[len(old):]
    out.sort_values(["series", "timestamp_utc", "revision"]).round({"value": 3}).to_csv(OUT, index=False)
    res = {"new": int((added["revision"] == 0).sum()), "revised": int((added["revision"] > 0).sum())}
    # B1: the delivery day's other inputs, one Parquet file per day (rewritten only by that day's runs)
    path = _extra_path(d_start)
    old_x = _read_extra(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    out_x = merge(old_x, snapshot_extra(h, d_start, d_end), seen_at)
    added_x = out_x.iloc[len(old_x):]
    if len(added_x) or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # exact values: rounding moved a weather value across a split of the wind model, and the parity check saw a difference
        out_x = out_x.sort_values(["series", "timestamp_utc", "revision"]).reset_index(drop=True)
        out_x.astype({"revision": int}).to_parquet(path, index=False, compression="zstd")
    res |= {"other_new": int((added_x["revision"] == 0).sum()), "other_revised": int((added_x["revision"] > 0).sum())}
    log.info("input vintage: %d new values, %d revisions; other inputs %d new, %d revised", res["new"], res["revised"],
             res["other_new"], res["other_revised"])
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
