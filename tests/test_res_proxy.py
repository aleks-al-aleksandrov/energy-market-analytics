"""Wind/solar estimated from the weather forecast (src/res_proxy.py, adopted in docs/experiments/2026-12-live-res-forecast.md)."""
import numpy as np
import pandas as pd
import pytest

from src import res_proxy
from src.experiments import live_res_forecast as study


def _frame(months: int = 9, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=24 * 30 * months, freq="h", tz="UTC")
    f = pd.DataFrame(index=idx)
    f["delivery_day"] = idx.tz_convert("Europe/Brussels").normalize().tz_localize(None)
    f["hour"], f["month"] = idx.hour, idx.month
    f["wfc_wind100_dobrich"] = rng.gamma(2.0, 3.0, len(idx))
    f["wfc_rad_stara_zagora"] = np.clip(np.sin((idx.hour - 6) / 12 * np.pi), 0, None) * 800
    f["wind_forecast"] = 40 * f["wfc_wind100_dobrich"] + rng.normal(0, 20, len(idx)).clip(0)
    f["solar_forecast"] = 3 * f["wfc_rad_stara_zagora"]
    f["load_forecast"] = 4000 + rng.normal(0, 100, len(idx))
    f["residual_load_forecast"] = f["load_forecast"] - f["wind_forecast"] - f["solar_forecast"]
    for c in ("res_load_ratio", "res_load_d_mean", "res_load_d_ramp"):
        f[c] = 0.0
    return f


def test_production_matches_the_study():
    f = _frame()
    for s in res_proxy.SERIES:
        pd.testing.assert_series_equal(res_proxy.estimate(f, s), study.wx_estimate(f, s))
    w, s = res_proxy.estimate(f, "wind_forecast"), res_proxy.estimate(f, "solar_forecast")
    pd.testing.assert_frame_equal(res_proxy.with_inputs(f, f["load_forecast"], w, s),
                                  study.with_inputs(f, f["load_forecast"], w, s))


def test_estimates_use_earlier_months_only_and_fill_the_live_day():
    f = _frame()
    est = res_proxy.estimate(f, "wind_forecast")
    month = pd.PeriodIndex(f["delivery_day"], freq="M")
    assert est[month < month.min() + res_proxy.MIN_MONTHS].isna().all()          # not enough history: no estimate
    late = month >= month.min() + res_proxy.MIN_MONTHS
    assert est[late].notna().all() and (est[late] >= 0).all()
    # changing the last month's ENTSO-E values (or blanking them, as live) does not change any estimate
    g = f.copy()
    g.loc[month == month.max(), ["wind_forecast", "solar_forecast"]] = np.nan
    pd.testing.assert_series_equal(res_proxy.estimate(g, "wind_forecast"), est)
    assert np.corrcoef(est[late], f.loc[late, "wind_forecast"])[0, 1] > 0.9


def test_substitute_recomputes_the_residual_load():
    f = _frame()
    out = res_proxy.substitute(f)
    late = out["wind_forecast"].notna()
    expected = out["load_forecast"] - out["wind_forecast"].fillna(0) - out["solar_forecast"].fillna(0)
    pd.testing.assert_series_equal(out["residual_load_forecast"], expected, check_names=False)
    assert not np.allclose(out.loc[late, "wind_forecast"], f.loc[late, "wind_forecast"])   # the ENTSO-E values are gone
    pd.testing.assert_series_equal(out["load_forecast"], f["load_forecast"])               # the load forecast stays


def test_a_frame_without_weather_is_left_alone():
    f = _frame().drop(columns=["wfc_wind100_dobrich", "wfc_rad_stara_zagora"])
    assert res_proxy.substitute(f) is f


class Model:
    def __init__(self):
        self.n = 0

    def fit(self, X, y):
        self.n = len(X)
        return self


def test_upgrade_to_schema_3_refits_on_the_new_frame(monkeypatch, tmp_path):
    from src import registry

    monkeypatch.setattr(registry, "CHECKSUMS", tmp_path / "state_checksums.json")
    monkeypatch.setattr(registry, "SAVED", [])
    seeded = []
    import src.ensemble as ensemble
    monkeypatch.setattr(ensemble, "seed_member_log", lambda f, feats, params: seeded.append(len(f)))

    f = pd.DataFrame({"delivery_day": pd.to_datetime(["2026-11-28", "2026-11-29", "2026-11-30"]),
                      "price_BG": [1.0, 2.0, np.nan], "a": [1.0, 2.0, 3.0]})
    old = {"models": {"point": Model(), "ridge": Model(), "q10": Model(), "q90": Model(), "spike": object()},
           "features": ["a"], "trained_until": "2026-11-29", "spike_threshold_eur": 1.0, "meta": {"schema": 2}}
    new = registry.upgrade(old, f, tmp_path / "b.joblib")
    assert registry.schema(new) == registry.SCHEMA and any(u.startswith("2->3") for u in new["meta"]["upgrades"])
    assert all(new["models"][k].n == 2 for k in ("point", "ridge", "q10", "q90"))     # the bundle's own rows only
    assert old["models"]["point"].n == 0 and seeded == [3]                             # the original untouched


@pytest.mark.parametrize("candidate", ["keep", "no_ws", "lag_ws"])
def test_study_live_frames_blank_what_a_morning_run_lacks(candidate):
    f = _frame(months=1)
    train, tests = study.frames(f, candidate)
    last = study.last_hour_mask(f)
    live = tests["live"]
    assert live.loc[last, "load_forecast"].isna().all() and live.loc[~last, "load_forecast"].notna().all()
    assert tests["live_noload"]["load_forecast"].isna().all()
    if candidate == "keep":
        assert live["wind_forecast"].isna().all()
        pd.testing.assert_series_equal(live.loc[~last, "residual_load_forecast"], live.loc[~last, "load_forecast"], check_names=False)
