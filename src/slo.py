"""Reliability target (ADR-0003 #17):  python -m src.slo

98 % of delivery days get a live forecast published before 11:30 Brussels time on D-1 (30 minutes before gate closure),
over a rolling 30 days. A day with no live forecast at all counts as missed. Measured from reports/forecast_log.csv
(the first live forecast of each hour is kept there, with the time it was generated); written to reports/slo.json.

The target is a promise about the pipeline, not about forecast quality: a backup (naive) forecast published in time meets
it, and the manifest says which model made it.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src import clock
from src import config as C
from src.settings import SETTINGS

log = logging.getLogger("slo")
TARGET = SETTINGS.reliability.target
WINDOW_DAYS = SETTINGS.reliability.window_days
MARGIN_MINUTES = SETTINGS.reliability.margin_minutes      # published by gate closure minus this
MIN_HOURS = 23                 # a full day (23 hours on the spring clock change)
LOG = C.REPORTS / "forecast_log.csv"
OUT = C.REPORTS / "slo.json"


def deadline(delivery_day: str | pd.Timestamp) -> pd.Timestamp:
    return clock.gate_closure(delivery_day) - pd.Timedelta(minutes=MARGIN_MINUTES)


def published_at(fl: pd.DataFrame) -> pd.Series:
    """Per delivery day: when its live forecast was complete (the latest generation time among its live hours), or NaT
    when fewer than MIN_HOURS hours are live."""
    live = fl[fl["is_live"].astype(str).str.lower() == "true"].copy()
    if live.empty:
        return pd.Series(dtype="datetime64[ns, UTC]")
    live["generated_at_utc"] = pd.to_datetime(live["generated_at_utc"], utc=True, format="mixed")
    g = live.groupby(live["delivery_day"].astype(str))
    when = g["generated_at_utc"].max()
    return when.where(g.size() >= MIN_HOURS)


def compute(fl: pd.DataFrame, now: pd.Timestamp | None = None) -> dict[str, Any]:
    now = now if now is not None else clock.now()
    tomorrow = clock.next_delivery_day(now).tz_localize(None)
    last = tomorrow if now >= deadline(tomorrow) else tomorrow - pd.Timedelta(days=1)   # newest day whose deadline passed
    days = [str(d.date()) for d in pd.date_range(end=last, periods=WINDOW_DAYS, freq="D")]
    if len(fl):
        first = str(pd.to_datetime(fl["delivery_day"].astype(str)).min().date())
        days = [d for d in days if d >= first]               # the record starts with the first logged day
    else:
        days = []
    when = published_at(fl) if len(fl) else pd.Series(dtype="datetime64[ns, UTC]")
    rows = []
    for d in days:
        t = when.get(d, pd.NaT)
        rows.append({"delivery_day": d, "published_utc": None if pd.isna(t) else t.isoformat(),
                     "met": bool(pd.notna(t) and t <= deadline(d))})
    met = sum(1 for r in rows if r["met"] is True)
    share = met / len(rows) if rows else None
    return {"target": TARGET, "window_days": WINDOW_DAYS, "rule": f"live forecast complete by gate closure minus {MARGIN_MINUTES} min "
            "(11:30 Brussels on D-1)", "days": len(rows), "met": met, "share": None if share is None else round(share, 4),
            "status": "no data" if share is None else "ok" if share >= TARGET else "missed",
            "missed_days": [r["delivery_day"] for r in rows if not r["met"]], "as_of_utc": now.isoformat(timespec="minutes")}


def update(path: Path | None = None, out: Path | None = None) -> dict[str, Any]:
    path, out = path or LOG, out or OUT
    fl = pd.read_csv(path, usecols=lambda c: c in ("delivery_day", "is_live", "generated_at_utc")) if path.exists() else pd.DataFrame()
    res = compute(fl)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    log.info("reliability: %s of %s days on time (%s)", res["met"], res["days"], res["status"])
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(update(), indent=2))
