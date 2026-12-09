"""Live band scores (ADR-0004): the interval score, the naive benchmark band, and the read model."""
import numpy as np
import pandas as pd
import pytest

from src import readmodels as R
from src import track_record as TR
from src.evaluate import holm, interval_score, pinball_loss


def test_interval_score_charges_width_and_ten_times_the_miss():
    y = np.array([100.0, 50.0, 180.0])
    lo, hi = np.array([80.0, 80.0, 80.0]), np.array([120.0, 120.0, 120.0])
    assert np.allclose(interval_score(y, lo, hi), [40.0, 40.0 + 10 * 30, 40.0 + 10 * 60])
    assert np.allclose(interval_score(y, lo, hi), 10 * (pinball_loss(y, lo, 0.1) + pinball_loss(y, hi, 0.9)))


def test_holm_adjusts_a_family_and_keeps_missing_values():
    adj = holm({"a": 0.01, "b": 0.04, "c": float("nan")})
    assert adj["a"] == pytest.approx(0.02) and adj["b"] == pytest.approx(0.04) and np.isnan(adj["c"])
    assert holm({"a": 0.03, "b": 0.02}) == pytest.approx({"a": 0.04, "b": 0.04})


def _prices(days: int = 120, start: str = "2026-08-01") -> pd.Series:
    idx = pd.date_range(pd.Timestamp(start, tz="Europe/Brussels"), periods=days * 24, freq="h").tz_convert("UTC")
    rng = np.random.default_rng(3)
    return pd.Series(100 + rng.normal(0, 5, len(idx)), index=idx)


def _day_hours(day: str) -> pd.Series:
    return pd.Series(pd.date_range(pd.Timestamp(day, tz="Europe/Brussels"), periods=24, freq="h").tz_convert("UTC"))


def test_naive_band_uses_only_days_before_the_delivery_day():
    p = _prices()
    day = "2026-11-20"
    ts = _day_hours(day)
    days = pd.Series(day, index=ts.index)
    base = TR.naive_band(p, ts, days)
    shocked = p.copy()
    shocked[ts] += 1000                                          # the delivery day itself must not move its own band
    assert np.allclose(TR.naive_band(shocked, ts, days)["naive_lo"] - base["naive_lo"], 0)
    prev = ts - pd.Timedelta(days=1)                            # D-1 is published before gate closure: it may move the band
    shocked2 = p.copy()
    shocked2[prev] += 1000
    assert not np.allclose(TR.naive_band(shocked2, ts, days)["naive_hi"], base["naive_hi"])
    # the band sits around the same hour yesterday
    yday = p.reindex(prev).to_numpy()
    assert (base["naive_lo"].to_numpy() < yday).all() and (base["naive_hi"].to_numpy() > yday).all()


def test_track_record_adds_band_scores(monkeypatch, tmp_path):
    p = _prices()
    monkeypatch.setattr(TR, "LOG", tmp_path / "log.csv")
    monkeypatch.setattr(TR, "OUT", tmp_path / "track.csv")
    import src.ingest as ingest
    monkeypatch.setattr(ingest, "load_raw", lambda key, source="entsoe": p.to_frame("price"))
    day = "2026-11-20"
    ts = _day_hours(day)
    actual = p.reindex(ts).to_numpy()
    log = pd.DataFrame({"timestamp_utc": ts, "delivery_day": day, "forecast_eur_mwh": actual, "p10_eur_mwh": actual - 10,
                        "p90_eur_mwh": actual + 10, "generated_at_utc": pd.Timestamp("2026-11-19 08:00", tz="UTC"), "is_live": True})
    log.loc[:5, "p90_eur_mwh"] = log.loc[:5, "forecast_eur_mwh"] - 5     # six hours where the price beat the band by 5
    log.to_csv(TR.LOG, index=False)
    d = TR.update()
    r = d.loc[day]
    assert r["above_90"] == pytest.approx(0.25) and r["below_10"] == 0
    assert r["interval_score"] == pytest.approx((18 * 20 + 6 * (5 + 10 * 5)) / 24)        # width 5, miss 5 on six hours
    assert r["interval_score_naive"] > 0 and 0 <= r["coverage_naive"] <= 1
    assert set(TR.BAND_COLUMNS) <= set(d.columns)


def test_band_record_is_hour_weighted_and_empty_without_columns():
    t = pd.DataFrame({"delivery_day": ["2026-12-01", "2026-12-02"], "hours": [24, 23], "mae_model": [10.0, 20.0],
                      "mae_naive": [12.0, 18.0]})
    assert R.band_record(t) == {}
    t = t.assign(interval_score=[100.0, 200.0], interval_score_naive=[150.0, 150.0], below_10=[0.1, 0.3], above_90=[0.0, 0.2],
                 band_width=[80.0, 90.0], band_width_naive=[100.0, 100.0])
    b = R.band_record(t)
    assert b["band_days"] == 2
    assert b["interval_score"] == pytest.approx((24 * 100 + 23 * 200) / 47)
    assert b["band_skill"] == pytest.approx(1 - b["interval_score"] / 150)
    rec = R.live_record(t, set())
    assert rec["interval_score"] == pytest.approx(b["interval_score"])
