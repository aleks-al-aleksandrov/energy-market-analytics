"""A4 a: the ENTSO-E canary flags a query that fails, comes back in the wrong shape or is stale."""
import pandas as pd

from src import canary as K

NOW = pd.Timestamp("2026-12-10 09:00", tz="Europe/Brussels")


def _series(newest: str, n: int = 24):
    idx = pd.date_range(end=pd.Timestamp(newest, tz="Europe/Brussels"), periods=n, freq="h")
    return pd.Series(range(n), index=idx, dtype=float)


def test_fresh_stale_wrong_shape_and_failure():
    s, e = NOW - pd.Timedelta(days=8), NOW + pd.Timedelta(days=2)
    assert K.check("prices/BG", lambda a, b: _series("2026-12-10 23:00"), s, e, NOW).ok
    stale = K.check("prices/BG", lambda a, b: _series("2026-12-07 23:00"), s, e, NOW)
    assert not stale.ok and stale.required and "days old" in stale.note
    flat = K.check("load/BG", lambda a, b: pd.DataFrame({"x": [1.0, 2.0]}), s, e, NOW)
    assert not flat.ok and "DatetimeIndex" in flat.note

    def boom(a, b):
        raise ConnectionError("down")
    r = K.check("load_forecast/BG", boom, s, e, NOW)
    assert not r.ok and r.required and "ConnectionError" in r.note


def test_event_data_may_be_empty():
    class NoMatchingDataError(Exception):
        pass

    def none(a, b):
        raise NoMatchingDataError()
    s, e = NOW - pd.Timedelta(days=8), NOW + pd.Timedelta(days=2)
    assert K.check("unavail_gen/BG", none, s, e, NOW).ok
    assert not K.check("generation/BG", none, s, e, NOW).ok
