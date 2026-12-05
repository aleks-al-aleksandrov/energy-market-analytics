"""Wind and solar for delivery day D estimated from the weather forecast, in place of ENTSO-E's day-ahead forecast.

Why: ENTSO-E's day-ahead wind/solar forecast for Bulgaria is published after gate closure (between about 11:10 and 15:37 UTC
in the run logs of Nov-Dec 2026), so every live run had it missing and computed the residual load as the load itself.
Measured on the walk-forward CV months, that cost the production ensemble EUR 3.42/MWh of MAE (21.34 -> 24.76).
Adopted by the pre-registered rule in docs/experiments/2026-12-live-res-forecast.md (candidate `wx_ws`, CV MAE 21.41 under
live inputs, Diebold-Mariano p < 0.001).

What: one LightGBM per series (wind_forecast, solar_forecast) on the Open-Meteo forecast issued on D-1 (the `wfc_*` columns)
plus hour and month, refitted for each calendar month on all earlier months only, clipped to [0, the training maximum].
Months with fewer than MIN_MONTHS earlier months get no estimate. The estimate replaces the ENTSO-E values in training and
live alike, and the residual-load features are recomputed from it exactly as clean.py / features.py do. The load forecast
itself is unchanged (it is published before gate closure; see the run-timing note in the same pre-registration).

The study keeps its own frozen copy (src/experiments/live_res_forecast.py); tests/test_res_proxy.py checks that both agree.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger("res_proxy")
SERIES = ("wind_forecast", "solar_forecast")
MIN_MONTHS = 6
PARAMS = dict(n_estimators=300, num_leaves=31)


def estimate(f: pd.DataFrame, series: str) -> pd.Series:
    """`series` estimated from the D-1 weather forecast: a model per calendar month, trained on all earlier months."""
    from src.models import make_lgbm
    cols = [c for c in f.columns if c.startswith("wfc_")] + ["hour", "month"]
    month = pd.PeriodIndex(f["delivery_day"], freq="M")
    out = pd.Series(np.nan, index=f.index)
    have = f[series].notna()
    if not have.any():
        return out
    first = month[have].min()
    for m in sorted(set(month)):
        if (m - first).n < MIN_MONTHS:
            continue
        tr = have & (month < m)
        model = make_lgbm(PARAMS).fit(f.loc[tr, cols], f.loc[tr, series])
        te = month == m
        out[te] = np.clip(model.predict(f.loc[te, cols]), 0, float(f.loc[tr, series].max()))
    return out


def with_inputs(f: pd.DataFrame, load: pd.Series, wind: pd.Series, solar: pd.Series) -> pd.DataFrame:
    """f with the system forecasts replaced and the residual-load features recomputed as clean.py / features.py do."""
    g = f.copy()
    g["load_forecast"], g["wind_forecast"], g["solar_forecast"] = load, wind, solar
    g["residual_load_forecast"] = load - wind.fillna(0) - solar.fillna(0)
    g["res_load_ratio"] = g["residual_load_forecast"] / g["load_forecast"]
    g["res_load_d_mean"] = g.groupby("delivery_day")["residual_load_forecast"].transform("mean")
    g["res_load_d_ramp"] = g["residual_load_forecast"] - g["res_load_d_mean"]
    return g


def substitute(f: pd.DataFrame) -> pd.DataFrame:
    """The production feature frame: wind/solar estimated from the weather forecast (see the module docstring)."""
    if not [c for c in f.columns if c.startswith("wfc_")] or not set(SERIES) <= set(f.columns) or "load_forecast" not in f:
        log.warning("no weather forecast or system forecasts in the frame: wind/solar left as they are")
        return f
    return with_inputs(f, f["load_forecast"], estimate(f, "wind_forecast"), estimate(f, "solar_forecast"))


def production_features(h: pd.DataFrame) -> pd.DataFrame:
    """build_features followed by the substitution: the frame every production model is trained and run on."""
    from src.features import build_features
    return substitute(build_features(h))
