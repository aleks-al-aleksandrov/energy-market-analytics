"""D2: the live record split by day type (calm, rising, surge, falling), with the rule fixed in advance."""
import pandas as pd
import pytest

from src import readmodels as R


def test_day_types_follow_the_fixed_thresholds():
    days = pd.date_range("2026-12-01", periods=6, freq="D")
    price = pd.Series([100, 105, 120, 200, 150, 150], index=days, dtype=float)
    t = R.day_types(price)
    assert pd.isna(t.iloc[0])                                     # no day before
    assert list(t.iloc[1:]) == ["calm", "rising", "surge", "falling", "calm"]


def test_a_missing_day_before_leaves_the_type_empty():
    price = pd.Series([100.0, 150.0], index=pd.to_datetime(["2026-12-01", "2026-12-03"]))
    assert R.day_types(price).isna().all()


def test_the_split_is_hour_weighted_per_type():
    days = pd.date_range("2026-12-01", periods=4, freq="D")
    price = pd.Series([100, 100, 140, 140], index=days, dtype=float)       # -, calm, surge, calm
    u = pd.DataFrame({"delivery_day": [d.strftime("%Y-%m-%d") for d in days[1:]], "hours": [24, 24, 23],
                      "mae_model": [10.0, 40.0, 20.0], "mae_naive": [20.0, 30.0, 20.0], "bias": [1.0, 30.0, -2.0]})
    out = R.live_by_day_type(u, price).set_index("type")
    assert out.loc["surge", "days"] == 1 and out.loc["surge", "skill"] == pytest.approx(1 - 40 / 30)
    assert out.loc["calm", "mae"] == pytest.approx((10 * 24 + 20 * 23) / 47)
