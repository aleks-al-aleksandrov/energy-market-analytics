"""Surge-signal features use only information known at gate closure for delivery day D."""
import numpy as np
import pandas as pd

from src.experiments import surge_experiment as S
from src.features import delivery_day


def _frame(days=40):
    idx = pd.date_range("2026-01-01", periods=24 * days, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    h = pd.DataFrame({f"price_{z}": 100 + rng.normal(0, 10, len(idx)) for z in ("BG", "RO", "GR", "HU")}, index=idx)
    for col in S.GEN.values():
        h[col] = 1000 + rng.normal(0, 50, len(idx))
    h["gen_energy_storage"] = 100.0
    f = pd.DataFrame({"delivery_day": delivery_day(idx).values}, index=idx)
    return h, f


def _rows_of(f, day):
    return f.index[f["delivery_day"] == pd.Timestamp(day)]


def test_stress_ignores_prices_of_day_d():
    h, f = _frame()
    d = "2026-01-30"
    a = S.stress_features(h, f).loc[_rows_of(f, d)]
    h2 = h.copy()
    h2.loc[_rows_of(f, d), :] = 9999.0                   # prices of D itself are not known at gate closure
    b = S.stress_features(h2, f).loc[_rows_of(f, d)]
    pd.testing.assert_frame_equal(a, b)


def test_genmix_ignores_generation_of_d_minus_1():
    h, f = _frame()
    d = "2026-01-30"
    a = S.genmix_features(h, f).loc[_rows_of(f, d)]
    h2 = h.copy()
    h2.loc[_rows_of(f, "2026-01-29"), list(S.GEN.values())] = 0.0     # D-1 is only partly published at gate closure
    b = S.genmix_features(h2, f).loc[_rows_of(f, d)]
    pd.testing.assert_frame_equal(a, b)
    assert a.notna().all().all()


def test_hydro_respects_publication_lag():
    h, f = _frame()
    weeks = pd.date_range("2025-11-02 23:00", "2026-02-15", freq="7D", tz="UTC")
    s = pd.Series(np.arange(len(weeks), dtype=float), index=weeks)
    out = S.hydro_features(s, f)
    d = pd.Timestamp("2026-01-30")
    used = out.loc[_rows_of(f, d), "hydro_storage"].iloc[0]
    week_used = s.index[int(used)].tz_convert("Europe/Brussels").tz_localize(None).normalize()
    assert week_used <= d - pd.Timedelta(days=S.HYDRO_LAG_DAYS)
    assert week_used > d - pd.Timedelta(days=S.HYDRO_LAG_DAYS + 7)
