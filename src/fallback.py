"""Backup forecasts (ADR-0003 #13): the day always gets a forecast, labelled with the model that made it.

Chain: adaptive ensemble -> LightGBM alone -> naive. The naive backup copies the newest complete day of BG prices hour by
hour (normally D-1, the live record's own baseline), with a 10-90 % band from that rule's errors over the last 30 days.

Model failures (bundle missing or broken, prediction error) do not fix themselves on a retry, so the backup is published at
once. Data failures (download or validation) usually do: before the last chance they stop the run so a later scheduled run
retries; from `LAST_CHANCE_MINUTES` before gate closure the naive backup is published from the cached prices instead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import clock
from src.settings import SETTINGS

CHAIN = SETTINGS.backup.chain
LAST_CHANCE_MINUTES = SETTINGS.run.last_chance_minutes   # 08:30 UTC in winter (docs/ops/external-trigger.md)
MIN_HOURS = SETTINGS.backup.min_hours                     # a source day needs at least this many published hours
BAND_DAYS = SETTINGS.backup.band_days


def is_last_chance(delivery_day: str | pd.Timestamp, now: pd.Timestamp | None = None) -> bool:
    now = now if now is not None else clock.now()
    return bool(now >= clock.gate_closure(delivery_day) - pd.Timedelta(minutes=LAST_CHANCE_MINUTES))


def naive_forecast(price: pd.Series, d_start: pd.Timestamp, d_end: pd.Timestamp, tz: str = clock.GATE_TZ) -> pd.DataFrame:
    """Hourly naive forecast for [d_start, d_end) from prices published before d_start (UTC index)."""
    hist = price[price.index < d_start].dropna()
    if hist.empty:
        raise ValueError("no published prices before the delivery day")
    local = hist.tz_convert(tz)
    day = pd.Series(pd.DatetimeIndex(local.index).normalize().tz_localize(None), index=local.index)
    counts = day.value_counts()
    complete = sorted(pd.Timestamp(str(d)) for d, n in counts.items() if n >= MIN_HOURS)
    if not complete:
        raise ValueError(f"no day with {MIN_HOURS}+ published prices")
    src = complete[-1]
    src_prices = local[day == src]
    shape = src_prices.groupby(pd.DatetimeIndex(src_prices.index).hour).mean().to_dict()
    idx = pd.date_range(d_start, d_end, freq="1h", inclusive="left")
    hours = pd.DatetimeIndex(idx.tz_convert(tz)).hour
    fc = pd.Series([shape.get(h, np.nan) for h in hours], index=idx, dtype=float).fillna(float(src_prices.mean()))
    # band: the same rule's errors (price minus the price 24 hours earlier) over the last BAND_DAYS days
    recent = hist[hist.index >= d_start - pd.Timedelta(days=BAND_DAYS + 1)]
    err = (recent - recent.shift(24, freq="h").reindex(recent.index)).dropna()
    lo, hi = (float(err.quantile(0.1)), float(err.quantile(0.9))) if len(err) >= 48 else (-0.25 * fc.abs().mean(), 0.25 * fc.abs().mean())
    out = pd.DataFrame({"forecast_eur_mwh": fc, "p10_eur_mwh": fc + min(lo, 0.0), "p90_eur_mwh": fc + max(hi, 0.0)}, index=idx)
    out.index.name = "timestamp_utc"
    out.attrs["source_day"] = str(src.date())
    return out.astype(float).replace([np.inf, -np.inf], np.nan)
