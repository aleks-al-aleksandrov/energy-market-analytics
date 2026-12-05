"""What a battery scheduled on each LIVE forecast earned at the published prices (ADR-0002, item 1).

For every delivery day with a live forecast (made before gate closure, reports/forecast_log.csv) and a full day of published
prices, a 1 MW / 2 MWh battery (the defaults of src/battery.py, as in the back-test study) is scheduled three ways and every
schedule is settled at the published prices:
    forecast   schedule on the live forecast
    naive      schedule on yesterday's published prices (same hour)
    perfect    schedule on the published prices themselves (the ceiling)
Days whose forecast ran with missing input prices are kept in the file but flagged `excluded`, the same rule as the live
track record (live_alarm.json `excluded_days` plus forecast_log `price_gap_hours` > 0).

Usage: python -m src.live_battery      (writes reports/live_battery.csv; called by the daily run)
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import battery as B
from src import config as C

log = logging.getLogger("live_battery")
OUT = C.REPORTS / "live_battery.csv"
COLUMNS = ["delivery_day", "hours", "forecast_eur", "naive_eur", "perfect_eur", "capture", "excluded"]


def excluded_days(fl: pd.DataFrame, alarm: dict | None) -> set[str]:
    days = set((alarm or {}).get("excluded_days", []))
    if "price_gap_hours" in fl:
        days |= set(fl.loc[pd.to_numeric(fl["price_gap_hours"], errors="coerce").fillna(0) > 0, "delivery_day"].astype(str))
    return days


def settle(fl: pd.DataFrame, prices: pd.Series, b: B.Battery | None = None, excluded: set[str] | None = None) -> pd.DataFrame:
    """One row per delivery day. `fl`: live forecast rows (timestamp_utc, delivery_day, forecast_eur_mwh);
    `prices`: published hourly prices indexed by UTC hour. Only days where every forecast hour has a price are settled."""
    b, excluded = b or B.Battery(), excluded or set()
    fl = fl.copy()
    fl["timestamp_utc"] = pd.to_datetime(fl["timestamp_utc"], utc=True)
    fl = fl.sort_values("timestamp_utc")
    fl["actual"] = prices.reindex(fl["timestamp_utc"]).to_numpy()
    fl["naive"] = prices.reindex(fl["timestamp_utc"] - pd.Timedelta(hours=24)).to_numpy()
    rows = []
    for day, g in fl.groupby(fl["delivery_day"].astype(str)):
        if g["actual"].isna().any() or g["forecast_eur_mwh"].isna().any() or len(g) < 23:
            continue                                            # prices not published yet, or a partial day
        actual = g["actual"].to_numpy(float)
        r = {"delivery_day": day, "hours": len(g)}
        for name, sched in (("forecast", g["forecast_eur_mwh"]), ("naive", g["naive"]), ("perfect", g["actual"])):
            s = sched.to_numpy(float)
            if np.isnan(s).any():
                r[f"{name}_eur"] = np.nan
                continue
            net = B.schedule_day(s, b)
            r[f"{name}_eur"] = float(np.sum(net * actual)) - B.costs(net, b)
        r["capture"] = r["forecast_eur"] / r["perfect_eur"] if r["perfect_eur"] > 0 else np.nan
        r["excluded"] = day in excluded
        rows.append(r)
    return pd.DataFrame(rows, columns=COLUMNS)


def summary(d: pd.DataFrame) -> dict | None:
    """Totals over the days that count (excluded days left out), with the annualised forecast revenue per MW."""
    if d is None or not len(d):
        return None
    u = d[~d["excluded"].astype(str).str.lower().eq("true")].dropna(subset=["forecast_eur", "perfect_eur"])
    if not len(u):
        return None
    tot = {k: float(u[f"{k}_eur"].sum()) for k in ("forecast", "naive", "perfect")}
    return dict(days=len(u), first=str(u["delivery_day"].min()), last=str(u["delivery_day"].max()), **{f"{k}_eur": v for k, v in tot.items()},
                capture=tot["forecast"] / tot["perfect"] if tot["perfect"] > 0 else float("nan"),
                naive_days=int(u["naive_eur"].notna().sum()),
                eur_per_mw_year=tot["forecast"] / len(u) * 365, beat_naive=int((u["forecast_eur"] > u["naive_eur"]).sum()))


def _prices() -> pd.Series:
    """Published BG prices: the raw cache (fresh in the daily job), topped up with reports/market_recent.csv."""
    parts = []
    try:
        from src.ingest import load_raw
        parts.append(load_raw("prices/BG").iloc[:, 0].resample("1h").mean())
    except (IndexError, OSError, ValueError) as exc:            # no raw cache (a fresh checkout): empty frame, unreadable file
        log.info("raw price cache unavailable: %s", str(exc)[:80])
    p = C.REPORTS / "market_recent.csv"
    if p.exists():
        m = pd.read_csv(p, usecols=["timestamp_utc", "price_BG"])
        parts.append(pd.Series(m["price_BG"].to_numpy(), index=pd.DatetimeIndex(pd.to_datetime(m["timestamp_utc"], utc=True))))
    if not parts:
        return pd.Series(dtype=float)
    s = parts[0]
    for q in parts[1:]:
        s = s.combine_first(q)
    return s[~s.index.duplicated()].sort_index()


def update() -> pd.DataFrame | None:
    path = C.REPORTS / "forecast_log.csv"
    if not path.exists():
        return None
    fl = pd.read_csv(path)
    fl = fl[fl["is_live"].astype(str).str.lower() == "true"]
    alarm_p = C.REPORTS / "live_alarm.json"
    alarm = json.loads(alarm_p.read_text()) if alarm_p.exists() else None
    d = settle(fl, _prices(), excluded=excluded_days(fl, alarm))
    d.round(2).to_csv(OUT, index=False)
    s = summary(d)
    if s:
        log.info("live battery: %d days, forecast EUR %.0f = %.0f%% of perfect (naive EUR %.0f)", s["days"], s["forecast_eur"],
                 100 * s["capture"], s["naive_eur"])
    return d


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    update()
