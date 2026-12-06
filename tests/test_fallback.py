"""Backup forecasts (ADR-0003 #13): naive copy of the newest complete day, its band, DST days, and the last-chance window."""
import numpy as np
import pandas as pd
import pytest

from src import clock, fallback


def _prices(start="2027-02-01", end="2027-03-28 22:00", tz_hours=None):
    idx = pd.date_range(start, end, freq="1h", tz="UTC", inclusive="left")
    hour = idx.tz_convert(clock.GATE_TZ).hour
    rng = np.random.default_rng(0)
    return pd.Series(100 + 30 * np.sin(hour / 24 * 2 * np.pi) + rng.normal(0, 5, len(idx)), index=idx)


def test_copies_the_newest_complete_day_hour_by_hour():
    p = _prices(start="2026-10-01", end="2026-12-05 23:00")
    d_start, d_end = clock.day_bounds("2026-12-07")         # D-1 (6 Dec) not published yet: the newest complete day is 5 Dec
    fc = fallback.naive_forecast(p, d_start, d_end)
    assert len(fc) == 24 and fc.attrs["source_day"] == "2026-12-05"
    src = p[p.index.tz_convert(clock.GATE_TZ).date == pd.Timestamp("2026-12-05").date()]
    assert np.allclose(fc["forecast_eur_mwh"].to_numpy(), src.to_numpy())
    assert (fc["p10_eur_mwh"] <= fc["forecast_eur_mwh"]).all() and (fc["forecast_eur_mwh"] <= fc["p90_eur_mwh"]).all()


@pytest.mark.parametrize("day, hours", [("2027-03-28", 23), ("2027-10-31", 25)])
def test_dst_days_get_every_hour(day, hours):
    p = _prices(start="2027-01-01", end="2027-11-01")
    d_start, d_end = clock.day_bounds(day)
    fc = fallback.naive_forecast(p[p.index < d_start], d_start, d_end)
    assert len(fc) == hours and fc["forecast_eur_mwh"].notna().all()


def test_a_partial_newest_day_is_skipped():
    p = _prices(start="2026-10-01", end="2026-12-06 08:00")                       # 6 Dec has only 8 hours
    d_start, d_end = clock.day_bounds("2026-12-07")
    assert fallback.naive_forecast(p, d_start, d_end).attrs["source_day"] == "2026-12-05"


def test_no_prices_raises():
    d_start, d_end = clock.day_bounds("2026-12-07")
    with pytest.raises(ValueError):
        fallback.naive_forecast(pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")), d_start, d_end)


def test_last_chance_window():
    # gate closure for 6 Dec: 5 Dec 11:00 UTC; last chance from 08:30 UTC
    assert not fallback.is_last_chance("2026-12-06", pd.Timestamp("2026-12-05 05:40", tz="UTC"))
    assert fallback.is_last_chance("2026-12-06", pd.Timestamp("2026-12-05 08:40", tz="UTC"))


def test_load_forecast_missing_counts_the_delivery_day_only():
    from src.predict_next_day import load_forecast_missing
    d0, d1 = pd.Timestamp("2026-12-07 22:00", tz="UTC"), pd.Timestamp("2026-12-08 22:00", tz="UTC")
    idx = pd.date_range(pd.Timestamp("2026-12-06 22:00", tz="UTC"), d1, freq="h", inclusive="left")
    h = pd.DataFrame({"load_forecast": 4000.0}, index=idx)
    assert not load_forecast_missing(h, d0, d1)
    h.loc[idx >= d1 - pd.Timedelta(hours=1), "load_forecast"] = float("nan")      # the last hour comes with the next day
    assert not load_forecast_missing(h, d0, d1)
    h.loc[idx >= d0, "load_forecast"] = float("nan")
    assert load_forecast_missing(h, d0, d1)
    assert load_forecast_missing(h.drop(columns="load_forecast"), d0, d1)
