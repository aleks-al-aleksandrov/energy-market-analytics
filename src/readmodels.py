"""Read models (ADR-0003 #28): one definition of the numbers every reader shows.

The dashboard, the API (and the static JSON the front end reads) and the morning brief each computed the live record
themselves, and they disagreed: the API counted the days whose forecast ran with missing input prices, the dashboard left
them out. The rules now live here, as plain functions of the published files, and every reader calls them:

    excluded_days(forecast_log, alarm)      days left out of every live score (the forecast ran with missing recent prices)
    live_record(track, excluded, log)       hour-weighted live record of the included days
    read_live_record(reports)               the same, straight from a reports folder (API, scripts)

Pandas only, so the dashboard host (light requirements) can import it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def excluded_days(forecast_log: pd.DataFrame | None, alarm: dict[str, Any] | None) -> set[str]:
    """The live alarm's excluded days plus every day logged with missing BG prices in the 72 hours before delivery."""
    days = {str(d) for d in (alarm or {}).get("excluded_days", [])}
    if forecast_log is not None and "price_gap_hours" in forecast_log:
        gap = pd.to_numeric(forecast_log["price_gap_hours"], errors="coerce").fillna(0) > 0
        days |= set(forecast_log.loc[gap, "delivery_day"].astype(str))
    return days


def backup_days(forecast_log: pd.DataFrame | None) -> list[str]:
    """Live days published by the backup chain's naive copy (they count: it is what was published)."""
    if forecast_log is None or "model_used" not in forecast_log:
        return []
    live = forecast_log["is_live"].astype(str).str.lower() == "true" if "is_live" in forecast_log else True
    return sorted(set(forecast_log.loc[live & (forecast_log["model_used"].astype(str) == "naive"), "delivery_day"].astype(str)))


def live_record(track: pd.DataFrame | None, excluded: set[str], forecast_log: pd.DataFrame | None = None) -> dict[str, Any] | None:
    """Hour-weighted live record over the included days; None when there is none."""
    if track is None or not len(track):
        return None
    t = track.copy()
    t["delivery_day"] = t["delivery_day"].astype(str)
    excl = sorted(set(t["delivery_day"]) & excluded)
    u = t[~t["delivery_day"].isin(excl)]
    if not len(u):
        return None
    hours = u["hours"].astype(float)

    def w(c: str) -> float:
        return float((u[c].astype(float) * hours).sum() / hours.sum())

    out: dict[str, Any] = dict(frame=u, all_days=len(t), days=len(u), excluded=excl, first=u["delivery_day"].min(),
                               last=u["delivery_day"].max(), mae=w("mae_model"), mae_naive=w("mae_naive"),
                               bias=w("bias") if "bias" in u else float("nan"),
                               coverage=w("coverage_10_90") if "coverage_10_90" in u else float("nan"),
                               closer=int((u["mae_model"] < u["mae_naive"]).sum()),
                               backup_days=[d for d in backup_days(forecast_log) if d in set(u["delivery_day"])])
    out["skill"] = 1 - out["mae"] / out["mae_naive"] if out["mae_naive"] else float("nan")
    if "mae_naive_w1" in u and u["mae_naive_w1"].notna().all():
        out["mae_naive_w1"] = w("mae_naive_w1")
    out.update(band_record(u))
    return out


# D2, written on 10 Dec 2026 before the split was computed on any live day (the thresholds are round numbers, not tuned):
# a delivery day's type is the change of its average price against the day before.
DAY_TYPES = (("falling", -np.inf, -0.10), ("calm", -0.10, 0.10), ("rising", 0.10, 0.30), ("surge", 0.30, np.inf))
DAY_TYPE_RULE = ("Day type = change of the day's average price against the day before: falling below −10%, calm within ±10%, "
                 "rising +10% to +30%, surge above +30% (fixed on 10 Dec 2026 before it was computed on live days).")


def day_types(daily_price: pd.Series) -> pd.Series:
    """Type of each day ('falling', 'calm', 'rising', 'surge') from a series of daily average prices indexed by day."""
    s = daily_price.sort_index()
    prev = s.shift(1)
    ok = prev.index.to_series().diff().dt.days.eq(1) & prev.abs().gt(1)       # the day before exists and is not near zero
    ch = ((s - prev) / prev.abs()).where(ok)
    out = pd.Series(pd.NA, index=s.index, dtype="object")
    for name, lo, hi in DAY_TYPES:
        out[(ch > lo) & (ch <= hi)] = name
    return out


def live_by_day_type(u: pd.DataFrame, daily_price: pd.Series) -> pd.DataFrame:
    """The live record split by day type: days, hour-weighted MAE of the model and the naive, skill and bias per type.

    `u` is live_record()['frame'] (included days only); `daily_price` the daily average BG price, which must reach one day
    before the first live day."""
    t = day_types(daily_price)
    d = u.copy()
    d["type"] = pd.to_datetime(d["delivery_day"]).map(t)
    rows = []
    for name, _lo, _hi in DAY_TYPES:
        g = d[d["type"] == name]
        if not len(g):
            continue
        h = g["hours"].astype(float)
        mae, naive = (float((g[c].astype(float) * h).sum() / h.sum()) for c in ("mae_model", "mae_naive"))
        rows.append(dict(type=name, days=len(g), mae=mae, mae_naive=naive, skill=1 - mae / naive if naive else float("nan"),
                         bias=float((g["bias"].astype(float) * h).sum() / h.sum()) if "bias" in g else float("nan")))
    return pd.DataFrame(rows)


def band_record(u: pd.DataFrame) -> dict[str, Any]:
    """Hour-weighted band scores (ADR-0004) over the days that have them; {} before the track record carries them.
    The model and the naive band are compared on the same days only."""
    need = ["interval_score", "interval_score_naive", "below_10", "above_90", "band_width", "band_width_naive"]
    if not set(need) <= set(u.columns):
        return {}
    b = u.dropna(subset=need)
    if not len(b):
        return {}
    hours = b["hours"].astype(float)

    def w(c: str) -> float:
        return float((b[c].astype(float) * hours).sum() / hours.sum())

    out = dict(band_days=len(b), interval_score=w("interval_score"), interval_score_naive=w("interval_score_naive"),
               below=w("below_10"), above=w("above_90"), width=w("band_width"), width_naive=w("band_width_naive"))
    out["band_skill"] = 1 - out["interval_score"] / out["interval_score_naive"] if out["interval_score_naive"] else float("nan")
    return out


def read_live_record(reports: Path) -> dict[str, Any] | None:
    def csv(name: str) -> pd.DataFrame | None:
        p = reports / name
        return pd.read_csv(p) if p.exists() else None

    alarm_p = reports / "live_alarm.json"
    alarm = json.loads(alarm_p.read_text()) if alarm_p.exists() else None
    fl = csv("forecast_log.csv")
    return live_record(csv("live_track_record.csv"), excluded_days(fl, alarm), fl)
