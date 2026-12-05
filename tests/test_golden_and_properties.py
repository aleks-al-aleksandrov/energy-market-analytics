"""Golden features and property-based leakage tests (ADR-0003 #23, #25).

Golden: the feature builder's output for a fixed synthetic input is stored in tests/fixtures/golden_features.parquet. A change
to any feature (a new lag, a different window, a fix) shows up here as a diff, so it is made on purpose, never by accident.
Regenerate after a deliberate change, and say why in the commit:   UPDATE_GOLDEN=1 python -m pytest tests/test_golden_and_properties.py

Properties: for random delivery days, random changes to anything published at or after the start of the delivery day (prices,
flows) leave every feature of that day unchanged. tests/test_feature_leakage.py checks fixed cases; hypothesis searches.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from test_feature_leakage import _hourly

from src import features as F

GOLDEN = Path(__file__).parent / "fixtures" / "golden_features.parquet"
H = _hourly(seed=0)
BASE = F.build_features(H)


def _golden_view(f: pd.DataFrame) -> pd.DataFrame:
    # two weeks are enough to pin every window and lag; rounded so float noise across platforms never matters
    days = (f["delivery_day"] >= pd.Timestamp("2025-03-15")) & (f["delivery_day"] < pd.Timestamp("2025-03-29"))
    out = f.loc[days].copy()
    num = out.select_dtypes("number").columns
    out[num] = out[num].astype(float).round(4)
    return out


def test_features_match_the_golden_file():
    got = _golden_view(BASE)
    if os.environ.get("UPDATE_GOLDEN") == "1" or not GOLDEN.exists():
        got.to_parquet(GOLDEN)
        if os.environ.get("UPDATE_GOLDEN") != "1":
            pytest.skip("golden file written for the first time")
    want = pd.read_parquet(GOLDEN)
    assert list(got.columns) == list(want.columns), "the feature set changed: regenerate the golden file on purpose"
    pd.testing.assert_frame_equal(got, want, check_freq=False, rtol=1e-6, atol=1e-4)


DAYS = pd.date_range("2025-02-15", "2025-04-20", freq="D")


@settings(max_examples=25, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow])
@given(day=st.sampled_from(list(DAYS)), seed=st.integers(0, 2**31 - 1), scale=st.floats(-500, 500),
       which=st.sampled_from(["price_BG", "price_RO", "price_GR", "price_HU", "net_import"]))
def test_nothing_from_the_delivery_day_on_changes_its_features(day, seed, scale, which):
    start = day.tz_localize("Europe/Brussels").tz_convert("UTC")
    if which == "net_import":                        # flows are used up to D-2 only
        start -= pd.Timedelta(days=1)
    h = H.copy()
    later = h.index >= start
    rng = np.random.default_rng(seed)
    h.loc[later, which] = h.loc[later, which] + scale * rng.random(int(later.sum()))
    f = F.build_features(h)
    rows = f["delivery_day"] == day
    # every model feature; the labels (the day's own price and its is_negative flag) are meant to change
    cols = [c for g in F.FEATURE_GROUPS.values() for c in g]
    pd.testing.assert_frame_equal(f.loc[rows, cols], BASE.loc[rows, cols])
