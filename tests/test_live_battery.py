"""Live battery tracker: settled at published prices, same days left out as the live record, partial days never settled."""
import numpy as np
import pandas as pd

from src import live_battery as L


def _day(day: str, prices: np.ndarray) -> pd.Series:
    idx = pd.date_range(pd.Timestamp(day, tz="Europe/Sofia"), periods=24, freq="h").tz_convert("UTC")
    return pd.Series(prices, index=idx)


def _log(day: str, forecast: np.ndarray) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp(day, tz="Europe/Sofia"), periods=24, freq="h").tz_convert("UTC")
    return pd.DataFrame({"timestamp_utc": idx, "delivery_day": day, "forecast_eur_mwh": forecast})


SHAPE = np.r_[np.full(6, 50.0), np.full(12, 100.0), np.full(6, 300.0)]


def test_a_perfect_forecast_captures_everything_and_naive_uses_yesterday():
    prices = pd.concat([_day("2026-11-09", SHAPE[::-1].copy()), _day("2026-11-10", SHAPE)])
    d = L.settle(_log("2026-11-10", SHAPE), prices)
    assert len(d) == 1 and np.isclose(d["capture"].iloc[0], 1.0)
    assert np.isclose(d["forecast_eur"].iloc[0], d["perfect_eur"].iloc[0])
    assert d["naive_eur"].iloc[0] < d["forecast_eur"].iloc[0]          # yesterday's mirrored shape schedules the wrong way


def test_days_without_all_published_prices_are_not_settled():
    prices = _day("2026-11-10", SHAPE).iloc[:20]                       # last four hours not published yet
    assert L.settle(_log("2026-11-10", SHAPE), prices).empty


def test_excluded_days_are_flagged_and_left_out_of_the_summary():
    prices = pd.concat([_day("2026-11-09", SHAPE), _day("2026-11-10", SHAPE), _day("2026-11-11", SHAPE)])
    fl = pd.concat([_log("2026-11-10", SHAPE), _log("2026-11-11", np.full(24, 100.0))])
    fl["price_gap_hours"] = np.r_[np.zeros(24), np.full(24, 30)]
    excl = L.excluded_days(fl, {"excluded_days": []})
    assert excl == {"2026-11-11"}
    d = L.settle(fl, prices, excluded=excl)
    s = L.summary(d)
    assert list(d["excluded"]) == [False, True] and s["days"] == 1 and np.isclose(s["capture"], 1.0)
