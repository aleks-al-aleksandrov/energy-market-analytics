"""The volatility and error scales of the band test use only information known at gate closure for delivery day D."""
import numpy as np
import pandas as pd

from src.experiments import band_tail_experiment as B


def _prices(days=30):
    idx = pd.date_range("2026-01-01", periods=24 * days, freq="h", tz="UTC")
    return pd.Series(100 + np.random.default_rng(0).normal(0, 20, len(idx)), index=idx)


def test_price_vol_ignores_prices_of_day_d():
    h = _prices()
    D = pd.Series(pd.to_datetime(["2026-01-20"]))
    a = B.price_vol(D, h)
    h2 = h.copy()
    local = h2.index.tz_convert("Europe/Brussels").tz_localize(None).normalize()
    h2[local == pd.Timestamp("2026-01-20")] = 5000.0                     # day D itself is not known when D is forecast
    assert np.allclose(a, B.price_vol(D, h2))
    h2[local == pd.Timestamp("2026-01-19")] = 5000.0                     # D-1 is known, so it must matter
    assert not np.allclose(a, B.price_vol(D, h2))


def test_ens_err_ignores_errors_of_day_d_and_respects_floor():
    days = pd.date_range("2026-01-01", "2026-01-20", freq="D")
    d = pd.DataFrame({"delivery_day": np.repeat(days, 24), "actual": 100.0, "ens": 101.0})
    D = d["delivery_day"] == pd.Timestamp("2026-01-20")
    a = B.ens_err(d)[D.to_numpy()]
    d2 = d.copy()
    d2.loc[D, "actual"] = 900.0
    assert np.allclose(a, B.ens_err(d2)[D.to_numpy()])
    assert np.all(a >= B.FLOOR)                                          # a 1 EUR error is floored at EUR 10
