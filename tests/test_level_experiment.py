"""Level corrections (src/experiments/level_experiment.py) may only use prices published before the delivery day."""
import numpy as np
import pandas as pd

from src.experiments import level_experiment as L


def _frame(days=30, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-01", periods=24 * days, freq="h", tz="UTC")
    d = pd.DataFrame({"timestamp_utc": ts, "delivery_day": ts.tz_localize(None).normalize(), "split": "cv"})
    d["actual"] = 100 + rng.normal(0, 10, len(d))
    d["ens"] = d["actual"] + rng.normal(5, 5, len(d))
    for m in L.MEMBERS:
        d[m] = d["actual"] + rng.normal(0, 8, len(d))
    return d


def test_no_look_ahead():
    d = _frame()
    day = pd.Timestamp("2025-01-20")
    base = L.corrections(d)
    d2 = d.copy()
    d2.loc[d2["delivery_day"] >= day, "actual"] += 500          # change the target day and everything after it
    moved = L.corrections(d2)
    for k in base:
        assert np.isclose(base[k].get(day, np.nan), moved[k].get(day, np.nan), equal_nan=True), k


def test_bias_correction_removes_constant_bias():
    d = _frame()
    d["ens"] = d["actual"] + 7.0
    c = L.corrections(d)["bias 7d"]
    assert np.allclose(c.dropna(), -7.0) and c.notna().sum() == 30 - 7
    assert np.allclose(L.apply(d, {"bias 7d": c})["bias 7d"][d["delivery_day"] >= pd.Timestamp("2025-01-08")],
                       d.loc[d["delivery_day"] >= pd.Timestamp("2025-01-08"), "actual"])
