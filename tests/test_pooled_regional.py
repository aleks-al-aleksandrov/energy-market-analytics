"""Pooled regional study: the decision rule and the pooled walk-forward (no real data)."""
import numpy as np
import pandas as pd
import pytest

from src.experiments import pooled_regional_experiment as P
from src.features import TARGET


def test_holm_is_step_down_and_monotone():
    adj = P.holm({"a": 0.01, "b": 0.04})
    assert adj["a"] == pytest.approx(0.02)
    assert adj["b"] == pytest.approx(0.04)
    adj = P.holm({"a": 0.03, "b": 0.02})
    assert adj["b"] == pytest.approx(0.04) and adj["a"] == pytest.approx(0.04)


def test_decide_needs_all_three_parts():
    cv = pd.DataFrame({"mae": [22.0, 21.7, 21.9], "surge_mae": [98.0, 97.0, 97.0], "dm_p": [np.nan, 0.01, 0.001]},
                      index=["base", "pool2", "pool3"])
    passing, winner, _ = P.decide(cv)
    assert passing == ["pool2"] and winner == "pool2"          # pool3 gains only 0.10
    cv.loc["pool2", "surge_mae"] = 98.5                         # surge guard
    assert P.decide(cv)[0] == []
    cv.loc["pool2", ["surge_mae", "dm_p"]] = [97.0, 0.03]       # Holm: 2 x 0.03 = 0.06 when pool3 has p 0.04
    cv.loc["pool3", "dm_p"] = 0.04
    assert P.decide(cv)[0] == []


class _Mean:
    def fit(self, X, y):
        self.n, self.v = len(X), float(y.mean())
        return self

    def predict(self, X):
        return np.full(len(X), self.v)


def _frame(price: float, days: int = 400) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz="UTC")
    f = pd.DataFrame({"x": 1.0, TARGET: price, "zone_RO": 0, "zone_HU": 0}, index=idx)
    f["delivery_day"] = idx.tz_convert("Europe/Brussels").normalize().tz_localize(None)
    return f


def test_pooled_walk_forward_trains_on_all_zones_and_predicts_bg_only():
    frames = {"BG": _frame(10.0), "RO": _frame(30.0)}
    m = pd.Period("2024-12", "M")
    p = P.pooled_walk_forward(frames, ["RO"], _Mean, ["x"], [m])
    bg_month = pd.PeriodIndex(frames["BG"]["delivery_day"], freq="M")
    assert p.index.equals(frames["BG"].index[bg_month == m])
    assert p.iloc[0] == pytest.approx(20.0)                     # equal BG and RO training rows before December
    assert P.pooled_walk_forward(frames, [], _Mean, ["x"], [m]).iloc[0] == pytest.approx(10.0)
