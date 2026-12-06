"""Surge recalibration layers (docs/experiments/2026-12-surge-recalibration.md): synthetic data only."""
import numpy as np
import pandas as pd

from src.experiments import surge_recal_experiment as S


def test_iso_never_caps_a_forecast_above_the_fitted_range():
    f = np.linspace(0, 300, 301)
    y = f + np.where(f > 250, 20.0, 0.0)
    layer = S.fit_iso(f, y)
    assert layer(np.array([500.0]))[0] >= 500.0          # held offset, not clipped to the largest fitted value
    assert abs(layer(np.array([100.0]))[0] - 100.0) < 1e-9


def test_tail_slope_is_clipped_and_only_lifts_above_the_knot():
    rng = np.random.default_rng(0)
    f = rng.uniform(0, 400, 5000)
    y = f + 0.2 * np.maximum(f - np.quantile(f, 0.9), 0)
    k, b = S.fit_tail(f, y)
    assert 0.15 < b < 0.25
    assert S.apply_tail(np.array([k - 1]), k, b)[0] == k - 1
    _, b_neg = S.fit_tail(f, f - 0.5 * np.maximum(f - 300, 0))
    assert b_neg == 0.0


def test_walk_forward_uses_earlier_months_only_and_warms_up():
    days = pd.date_range("2024-01-01", "2024-09-30", freq="D")
    rows = [dict(delivery_day=str(d.date()), actual=float(i % 300), naive=0.0, ada4=float(i % 300)) for i, d in
            enumerate(np.repeat(days, 2))]
    d = pd.DataFrame(rows)
    d.loc[pd.PeriodIndex(d["delivery_day"], freq="M") == pd.Period("2024-09"), "actual"] = 1e6   # the future must not leak
    d["base"] = d["ada4"]
    out, fits = S.walk_forward(d, "ada4")
    assert (fits["layer"].iloc[:S.MIN_MONTHS] == "identity").all() and fits["layer"].iloc[S.MIN_MONTHS] == "fitted"
    sep = pd.PeriodIndex(out["delivery_day"], freq="M") == pd.Period("2024-09")
    assert out.loc[sep, "tail"].max() < 1e3 and out.loc[sep, "iso"].max() < 1e3


def test_decide_needs_all_three_parts():
    cv = pd.DataFrame({"mae": [20.0, 20.05, 20.5], "surge_mae": [90.0, 87.0, 85.0], "surge_dm_p": [np.nan, 0.01, 0.01]},
                      index=["base", "iso", "tail"])
    assert S.decide(cv) == (["iso"], "iso")              # tail is better on surges but breaks the overall guard
