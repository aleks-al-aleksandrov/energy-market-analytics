"""Live track record of the next-day forecasts.

predict_next_day appends every forecast to reports/forecast_log.csv together with the time it was generated.
A forecast only counts as *live* if it was generated before day-ahead gate closure (12:00 CET on D-1); later
runs (re-runs, back-fills) are logged but excluded. This module scores live forecasts against the published
prices and the naive baseline, once the prices are available in the raw price cache.

Band scores (ADR-0004): coverage alone rewards a band for being wide. Each day also gets the interval score of the 80 %
band (width plus 10 x how far prices landed outside it; lower is better), the pinball loss of each edge, the share of
hours below and above the band, and the same interval score for a naive benchmark band: same hour yesterday, widened by
the 10th and 90th percentiles of that rule's errors in the same market hour over the previous 90 delivery days
(historical simulation; every input is known at gate closure).

Usage: python -m src.track_record          (called automatically by predict_next_day)
"""
from __future__ import annotations

import logging
from typing import cast

import numpy as np
import pandas as pd

from src import clock
from src import config as C
from src.evaluate import interval_score, pinball_loss

log = logging.getLogger("track_record")
LOG = C.REPORTS / "forecast_log.csv"
OUT = C.REPORTS / "live_track_record.csv"
GATE_TZ = "Europe/Brussels"
BAND_ALPHA = 0.2                 # the published band is the central 80 % interval (P10-P90)
NAIVE_BAND_DAYS = 90             # benchmark window, fixed in ADR-0004 before any live comparison was computed
BAND_COLUMNS = ["below_10", "above_90", "band_width", "pinball_10", "pinball_90", "interval_score", "interval_score_naive",
                "coverage_naive", "band_width_naive"]


def naive_band(prices: pd.Series, ts: pd.Series, days: pd.Series, window: int = NAIVE_BAND_DAYS) -> pd.DataFrame:
    """Benchmark band for the hours `ts` (UTC) of delivery days `days`: the same hour yesterday plus the 10th and 90th
    percentiles of that rule's errors (price - price 24 h earlier) in the same market hour, over the `window` delivery
    days before the delivery day. Day D-1's prices are published on D-2, so every error used is known at gate closure."""
    err = (prices - prices.shift(24)).dropna()
    mkt = cast(pd.DatetimeIndex, err.index).tz_convert(GATE_TZ)
    e_day = pd.DatetimeIndex(mkt.normalize().tz_localize(None))
    e_hour = mkt.hour
    t = pd.DatetimeIndex(pd.to_datetime(ts, utc=True))
    t_hour = t.tz_convert(GATE_TZ).hour
    t_day = pd.DatetimeIndex(pd.to_datetime(days.astype(str)))
    lo = np.full(len(t), np.nan)
    hi = np.full(len(t), np.nan)
    for d in t_day.unique():
        w = (e_day >= d - pd.Timedelta(days=window)) & (e_day < d)
        if not w.any():
            continue
        q = err[w].groupby(e_hour[w]).quantile([0.1, 0.9]).unstack()     # type: ignore[arg-type]  # a list is valid
        sel = t_day == d
        lo[sel] = q[0.1].reindex(t_hour[sel]).to_numpy()
        hi[sel] = q[0.9].reindex(t_hour[sel]).to_numpy()
    naive = prices.shift(24).reindex(t).to_numpy()
    return pd.DataFrame({"naive_lo": naive + lo, "naive_hi": naive + hi}, index=ts.index)


def append_forecast(out: pd.DataFrame, generated_at: pd.Timestamp) -> None:
    """Add one forecast to the log; the first forecast of a delivery hour is never overwritten."""
    rows = out.reset_index().rename(columns={out.index.name or "index": "timestamp_utc"})
    rows["timestamp_utc"] = pd.to_datetime(rows["timestamp_utc"], utc=True)
    gate = clock.gate_closures(rows["delivery_day"])           # 12:00 Brussels wall-clock time on D-1, also on DST days
    rows["generated_at_utc"] = generated_at.tz_convert("UTC")
    rows["is_live"] = rows["generated_at_utc"] < gate
    keep = ["timestamp_utc", "delivery_day", "forecast_eur_mwh", "p10_eur_mwh", "p90_eur_mwh", "spike_probability",
            "generated_at_utc", "is_live", "model_trained_until", "price_gap_hours", "model_used"]
    new = rows[[c for c in keep if c in rows]]
    if LOG.exists():
        old = pd.read_csv(LOG, parse_dates=["timestamp_utc", "generated_at_utc"])
        new = pd.concat([old, new])
    # keep the earliest live forecast per hour (a re-run after gate closure must not replace it)
    new = new.sort_values(["timestamp_utc", "is_live", "generated_at_utc"], ascending=[True, False, True])
    new.drop_duplicates(subset=["timestamp_utc"], keep="first").sort_values("timestamp_utc").to_csv(LOG, index=False)


def update() -> pd.DataFrame | None:
    if not LOG.exists():
        return None
    fl = pd.read_csv(LOG, parse_dates=["timestamp_utc", "generated_at_utc"])
    fl = fl[fl["is_live"].astype(str).str.lower() == "true"]
    from src.ingest import load_raw  # freshly refreshed raw price cache (hourly.parquet may be stale in the daily job)
    h = load_raw("prices/BG").iloc[:, 0].resample("1h").mean()
    fl["timestamp_utc"] = pd.to_datetime(fl["timestamp_utc"], utc=True)
    fl["actual"] = h.reindex(fl["timestamp_utc"]).to_numpy()
    fl["naive"] = h.shift(24).reindex(fl["timestamp_utc"]).to_numpy()
    fl["naive_w1"] = h.shift(168).reindex(fl["timestamp_utc"]).to_numpy()        # same hour, same weekday last week
    fl = fl.dropna(subset=["actual"])
    if fl.empty:
        pd.DataFrame(columns=["delivery_day", "hours", "mae_model", "mae_naive", "mae_naive_w1", "bias", "coverage_10_90",
                              "avg_price", *BAND_COLUMNS]).to_csv(OUT, index=False)
        return None
    e = fl["actual"] - fl["forecast_eur_mwh"]
    fl["abs_err"], fl["abs_naive"], fl["err"] = e.abs(), (fl["actual"] - fl["naive"]).abs(), e
    fl["abs_naive_w1"] = (fl["actual"] - fl["naive_w1"]).abs()
    y, lo, hi = fl["actual"], fl["p10_eur_mwh"], fl["p90_eur_mwh"]
    fl["inside"] = (y >= lo) & (y <= hi)
    fl["below"], fl["above"], fl["width"] = y < lo, y > hi, hi - lo
    fl["pb10"], fl["pb90"] = pinball_loss(y, lo, BAND_ALPHA / 2), pinball_loss(y, hi, 1 - BAND_ALPHA / 2)
    fl["is80"] = interval_score(y, lo, hi, BAND_ALPHA)
    nb = naive_band(h, fl["timestamp_utc"], fl["delivery_day"])
    fl["is80_naive"] = interval_score(y, nb["naive_lo"], nb["naive_hi"], BAND_ALPHA)
    fl["inside_naive"] = ((y >= nb["naive_lo"]) & (y <= nb["naive_hi"])).astype(float).where(nb["naive_lo"].notna())
    fl["width_naive"] = nb["naive_hi"] - nb["naive_lo"]
    day = fl.groupby("delivery_day").agg(hours=("actual", "size"), mae_model=("abs_err", "mean"), mae_naive=("abs_naive", "mean"),
                                         mae_naive_w1=("abs_naive_w1", "mean"),
                                         bias=("err", "mean"), coverage_10_90=("inside", "mean"), avg_price=("actual", "mean"),
                                         below_10=("below", "mean"), above_90=("above", "mean"), band_width=("width", "mean"),
                                         pinball_10=("pb10", "mean"), pinball_90=("pb90", "mean"), interval_score=("is80", "mean"),
                                         interval_score_naive=("is80_naive", "mean"), coverage_naive=("inside_naive", "mean"),
                                         band_width_naive=("width_naive", "mean"))
    day.round(3).to_csv(OUT)
    log.info("live track record: %d days, MAE %.1f vs naive %.1f", len(day), fl["abs_err"].mean(), fl["abs_naive"].mean())
    return day


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    update()
