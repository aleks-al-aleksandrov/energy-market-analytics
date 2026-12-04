"""DuckDB store: the SQL live record follows the same rules as the pandas one, and the file is read-only and swapped whole."""
import numpy as np
import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")
from src import warehouse as W                                         # noqa: E402


def _hours(day: str) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(day, tz="Europe/Sofia"), periods=24, freq="h").tz_convert("UTC")


@pytest.fixture
def store(tmp_path):
    ts = _hours("2026-11-09").append(_hours("2026-11-10")).append(_hours("2026-11-11"))
    price = np.r_[np.full(24, 100.0), np.full(24, 120.0), np.full(24, 150.0)]
    prices = pd.DataFrame({"ts": ts, "price": price})
    rows = []
    for day, fc in (("2026-11-10", 110.0), ("2026-11-11", 140.0)):
        for t in _hours(day):
            rows.append(dict(timestamp_utc=t, delivery_day=day, forecast_eur_mwh=fc, p10_eur_mwh=fc - 15, p90_eur_mwh=fc + 15,
                             is_live=True, model_trained_until="2026-11-01", price_gap_hours=0))
    for t in _hours("2026-11-09"):                                     # a back-fill after gate closure: never counted
        rows.append(dict(timestamp_utc=t, delivery_day="2026-11-09", forecast_eur_mwh=0.0, p10_eur_mwh=0, p90_eur_mwh=0,
                         is_live=False, model_trained_until="2026-11-01", price_gap_hours=0))
    pd.DataFrame(rows).to_csv(tmp_path / "forecast_log.csv", index=False)
    pd.DataFrame({"delivery_day": ["2026-11-10", "2026-11-11"], "mae_model": [10.0, 10.0]}).to_csv(
        tmp_path / "live_track_record.csv", index=False)
    path = tmp_path / "w.duckdb"
    counts = W.build(path, prices=prices, gas=pd.DataFrame({"gas_day": [pd.Timestamp("2026-11-10")], "series": ["demand"],
                                                            "gwh": [100.0]}),
                     excluded=pd.DataFrame({"day": [pd.Timestamp("2026-11-11").date()]}), reports=tmp_path)
    return path, counts


def test_live_daily_scores_live_hours_against_published_prices_and_naive(store):
    path, counts = store
    assert counts["prices_bg_hourly"] == 72 and counts["gas_flows"] == 1
    d = W.query("SELECT * FROM live_daily ORDER BY delivery_day", path)
    assert list(d["delivery_day"].astype(str)) == ["2026-11-10", "2026-11-11"]       # the non-live day is not there
    assert np.allclose(d["mae_model"], [10.0, 10.0]) and np.allclose(d["mae_naive"], [20.0, 30.0])
    assert np.allclose(d["bias"], [10.0, 10.0]) and np.allclose(d["coverage_10_90"], [1.0, 1.0])
    assert list(d["excluded"]) == [False, True]


def test_monthly_view_leaves_out_excluded_days_and_cross_check_agrees(store):
    path, _ = store
    m = W.query("SELECT * FROM live_monthly", path)
    assert len(m) == 1 and m["days"].iloc[0] == 1 and np.isclose(m["skill"].iloc[0], 1 - 10 / 20)
    assert np.allclose(W.check(path)["diff"], 0.0)


def test_store_is_read_only_and_swapped_whole(store, tmp_path):
    path, _ = store
    assert not (tmp_path / "w.building.duckdb").exists()
    with pytest.raises(Exception):
        W.query("CREATE TABLE x AS SELECT 1", path)
