"""Shadow arm of docs/experiments/2026-12-shadow-adr0004.md: the hour-and-side band offsets and the registered decision."""
import numpy as np
import pandas as pd

from src import shadow
from src import shadow_adr0004 as S


def _hist(days=120, seed=1):
    """A raw band that is right by day but far too narrow at night (Sofia 22-06)."""
    idx = pd.date_range("2026-06-01 21:00", periods=24 * days, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    night = np.isin(S.day_part(idx), ["night"])
    y = 100 + rng.normal(0, np.where(night, 30, 10))
    return pd.DataFrame({"delivery_day": idx.tz_convert("Europe/Brussels").tz_localize(None).normalize(),
                         "q10": 100 - 12.8, "q90": 100 + 12.8, "actual": y}, index=idx)


def test_offsets_are_wider_for_the_part_that_misses():
    offs = S.band_hs_offsets(_hist())
    assert set(offs) == {"night", "morning", "midday", "evening"}
    assert offs["night"][0] > offs["midday"][0] + 10 and offs["night"][1] > offs["midday"][1] + 10


def test_registration_is_holm_adjusted_with_three_routes():
    assert shadow.ADR0004_1.holm and shadow.ADR0004_1.decision_days == 60
    assert shadow.ADR0004_1.routes == {"pool3": ("point", "surge"), "band_hs": ("band",)}


def _live(days, band_hs_better=True, seed=2):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-12-10 23:00", periods=24 * days, freq="h", tz="UTC")
    y = rng.normal(100, 20, len(idx))
    h = pd.DataFrame({"timestamp_utc": idx, "delivery_day": [str(d.date()) for d in idx.tz_convert("Europe/Brussels")],
                      "actual": y, "lgbm": y + rng.normal(0, 15, len(idx)), "pool3": y + rng.normal(0, 15, len(idx)),
                      "p10": 40.0, "p90": 160.0, "excluded": False})
    h["p10_hs"], h["p90_hs"] = (74.4, 125.6) if band_hs_better else (40.0, 160.0)
    return h


def test_verdict_collects_until_60_days_then_decides():
    v = S.verdict(_live(20))
    assert v["counted_days"] == 20 and not v["final"] and v["band_hs"]["outcome"] == "collecting"
    v = S.verdict(_live(70))
    assert v["counted_days"] == 60 and v["final"]
    assert v["band_hs"]["outcome"] == "adopt" and v["pool3"]["outcome"] == "stop"     # same noise: no pool3 gain
    assert S.verdict(_live(70, band_hs_better=False))["band_hs"]["outcome"] == "stop"


def test_a_day_missing_a_candidate_is_not_counted():
    h = _live(10)
    h.loc[h["delivery_day"] == h["delivery_day"].iloc[0], "pool3"] = np.nan
    assert S.verdict(h)["counted_days"] == 9


def test_log_keeps_the_first_live_forecast_of_an_hour(tmp_path):
    idx = pd.date_range("2026-12-10 23:00", periods=24, freq="h", tz="UTC")
    rows = pd.DataFrame({c: 1.0 for c in S.COMPARED}, index=idx).assign(pool3_trained_until="2026-12-07")
    day = pd.Timestamp("2026-12-11")
    path = tmp_path / "log.csv"
    shadow.append(rows, day, pd.Timestamp("2026-12-10 07:00", tz="UTC"), path=path, columns=S.LOG_COLUMNS)
    lg = shadow.append(rows.assign(pool3=2.0), day, pd.Timestamp("2026-12-10 08:00", tz="UTC"), path=path, columns=S.LOG_COLUMNS)
    assert len(lg) == 24 and (lg["pool3"] == 1.0).all() and lg["is_live"].all()
