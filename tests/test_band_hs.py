"""The hour-and-side band study (docs/experiments/2026-12-shadow-adr0004.md): day parts and the decision rule."""
import numpy as np
import pandas as pd

from src.experiments import band_hs_experiment as B


def test_day_parts_follow_sofia_start_hours_across_daylight_saving():
    winter = pd.date_range("2026-12-09 22:00", periods=24, freq="h", tz="UTC")     # Sofia = UTC+2: starts 00:00
    parts = B.day_part(winter)
    assert list(parts[:6]) == ["night"] * 6 and parts[6] == "morning" and parts[10] == "midday" and parts[17] == "evening"
    assert parts[22] == "night" and parts[21] == "evening"
    summer = pd.date_range("2026-07-09 21:00", periods=24, freq="h", tz="UTC")     # Sofia = UTC+3
    assert B.day_part(summer)[6] == "morning"


def _cv(lo_hs, hi_hs, days=40, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(100, 20, days * 24)
    return pd.DataFrame({"actual": y, "delivery_day": np.repeat(np.arange(days), 24),
                         "lo_prod": 60.0, "hi_prod": 140.0, "lo_hs": lo_hs, "hi_hs": hi_hs})


def test_a_clearly_sharper_calibrated_band_is_adopted_and_a_worse_one_stops():
    assert B.decide(_cv(74.4, 125.6))["verdict"] == "adopt"       # the 10/90 % quantiles of N(100, 20): calibrated, narrower
    assert B.decide(_cv(20.0, 180.0))["verdict"] == "stop"        # far too wide: much worse score
    assert B.decide(_cv(60.0, 140.0))["verdict"] == "shadow"      # identical: not better, not worse
