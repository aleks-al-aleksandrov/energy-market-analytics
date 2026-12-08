"""The live-day chart on the Forecast page: published forecast against the price that cleared."""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "app"))
import data  # noqa: E402


def _log():
    ts = pd.date_range("2026-12-07 23:00", periods=24, freq="h", tz="UTC")
    live = pd.DataFrame({"timestamp_utc": ts.astype(str), "delivery_day": "2026-12-08", "forecast_eur_mwh": 100.0,
                         "p10_eur_mwh": 80.0, "p90_eur_mwh": 120.0, "generated_at_utc": "2026-12-07 08:52:00+00:00", "is_live": True})
    late = live.assign(forecast_eur_mwh=999.0, generated_at_utc="2026-12-07 13:39:00+00:00", is_live=True)   # after the gate
    test = live.assign(delivery_day="2026-12-09", is_live=False)                                            # not a live run
    return pd.concat([late, live, test], ignore_index=True)


def _market(hours=48):
    ts = pd.date_range("2026-12-06 23:00", periods=hours, freq="h", tz="UTC")
    return pd.DataFrame({"timestamp_utc": ts.astype(str), "price_BG": [50.0] * 24 + [110.0] * (hours - 24)})


def test_uses_the_published_live_forecast_and_scores_like_the_track_record():
    lv = data.live_day_frame(_log(), _market())
    assert list(lv["delivery_day"].unique()) == ["2026-12-08"]           # the non-live run is ignored
    assert (lv["forecast"] == 100.0).all()                              # the first (published) run, not the later one
    assert (lv["actual"] == 110.0).all() and (lv["naive"] == 50.0).all()  # naive = same hour yesterday
    assert lv["time"].iloc[0] == pd.Timestamp("2026-12-08 01:00")      # Sofia time


def test_a_day_without_prices_is_left_out():
    assert data.live_day_frame(_log(), _market(hours=24)) is None
    assert data.live_day_frame(None, _market()) is None
