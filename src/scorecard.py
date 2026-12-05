"""Fixed-window scorecard: the same windows and metrics for every model and every live model version.  (ADR-0001)

Metrics per window (forecast minus actual, EUR/MWh):
    mae, rmse, bias        bias > 0 means the forecast ran too high
    spike_mae              MAE on the most expensive 5 % of hours of that window (the hours that matter most for trading)
    skill, spike_skill     1 - error / error of "same hour yesterday" on the same hours

Windows are fixed, so a new model or version is compared like for like:
    backtest  CV (Jul 2024 - Jul 2026), holdout (Aug - Oct 2026; inspected before, reported only), Oct 2026 surge
    live      all live days, and each model version (`model_trained_until`) on its own live days

Live days whose forecast ran with missing recent prices are left out, as in the live alarm (src/live_alarm.py).

Usage: python -m src.scorecard   (writes reports/scorecard.csv; called by predict_next_day)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src import config as C

log = logging.getLogger("scorecard")
OUT = C.REPORTS / "scorecard.csv"
SPIKE_Q = 0.95
BACKTEST_MODELS = {"ada4": "Production ensemble", "lgbm_monthly": "LightGBM (monthly refit)", "lear_weekly": "LEAR",
                   "naive_d1": "Same hour yesterday"}
WINDOWS = {"CV Jul 2024 - Jul 2026": ("cv", None), "Holdout Aug - Oct 2026": ("holdout", None),
           "Surge Oct 2026": ("holdout", "2026-10")}


def metrics(actual, pred, naive) -> dict:
    a, p, n = (np.asarray(x, dtype=float) for x in (actual, pred, naive))
    ok = np.isfinite(a) & np.isfinite(p) & np.isfinite(n)
    a, p, n = a[ok], p[ok], n[ok]
    if not len(a):
        return {}
    e, en = p - a, n - a
    spike = a >= np.quantile(a, SPIKE_Q)
    mae, mae_n = np.abs(e).mean(), np.abs(en).mean()
    s_mae, s_n = np.abs(e[spike]).mean(), np.abs(en[spike]).mean()
    return dict(hours=int(len(a)), mae=mae, rmse=float(np.sqrt((e ** 2).mean())), bias=e.mean(), spike_mae=s_mae,
                spike_threshold=float(np.quantile(a, SPIKE_Q)), skill=1 - mae / mae_n, spike_skill=1 - s_mae / s_n)


def backtest() -> list[dict]:
    p = C.REPORTS / "phase1_predictions.csv"
    if not p.exists():
        return []
    d = pd.read_csv(p, parse_dates=["delivery_day"])
    rows = []
    for win, (split, month) in WINDOWS.items():
        w = d[d["split"] == split]
        if month:
            w = w[w["delivery_day"].dt.strftime("%Y-%m") == month]
        for col, name in BACKTEST_MODELS.items():
            if col in w:
                m = metrics(w["actual"], w[col], w["naive_d1"])
                if m:
                    rows.append(dict(source="backtest", window=win, model=name, days=int(w["delivery_day"].nunique()), **m))
    return rows


def _actual_prices() -> pd.Series:
    try:
        from src.ingest import load_raw
        return load_raw("prices/BG").iloc[:, 0].resample("1h").mean()
    except (IndexError, OSError, ValueError):   # the dashboard / CI have no raw cache: use the published recent prices
        m = pd.read_csv(C.REPORTS / "market_recent.csv", parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
        return m["price_BG"].resample("1h").mean()


def live(h: pd.Series | None = None) -> list[dict]:
    p = C.REPORTS / "forecast_log.csv"
    if not p.exists():
        return []
    from src.live_alarm import gap_days
    f = pd.read_csv(p)
    f = f[f["is_live"].astype(str).str.lower() == "true"].copy()
    f = f[~f["delivery_day"].astype(str).isin(gap_days())]
    h = _actual_prices() if h is None else h
    ts = pd.DatetimeIndex(pd.to_datetime(f["timestamp_utc"], utc=True))
    f["actual"], f["naive"] = h.reindex(ts).to_numpy(), h.shift(24).reindex(ts).to_numpy()
    f = f.dropna(subset=["actual"])
    rows = []
    groups = [("All live days", f)] + [(f"Live, model trained to {v}", g) for v, g in f.groupby("model_trained_until")]
    for win, g in groups:
        m = metrics(g["actual"], g["forecast_eur_mwh"], g["naive"])
        if m:
            rows.append(dict(source="live", window=win, model="Production ensemble", days=int(g["delivery_day"].nunique()), **m))
    return rows


def update(h: pd.Series | None = None) -> pd.DataFrame:
    t = pd.DataFrame(backtest() + live(h))
    if len(t):
        t.round(4).to_csv(OUT, index=False)
        log.info("scorecard: %d rows", len(t))
    return t


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(update().round(3).to_string(index=False))
