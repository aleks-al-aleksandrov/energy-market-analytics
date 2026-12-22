"""B2: live/back-test parity (src/parity.py)."""
import numpy as np
import pandas as pd

from src import parity


def _rows(day="2026-12-08", n=24, **cols):
    idx = pd.date_range(f"{day} 00:00", periods=n, freq="h", tz="UTC") - pd.Timedelta(hours=1)
    return pd.DataFrame({"delivery_day": pd.Timestamp(day), **cols}, index=idx)


def test_identical_frames_have_no_difference():
    live = pd.DataFrame({"a": np.arange(24.0), "b": np.ones(24)})
    res = parity.compare(live, live.copy())
    assert res["hours_differ"].sum() == 0 and set(res["feature"]) == {"a", "b"}


def test_a_shifted_hour_a_one_sided_value_and_rounding():
    live = pd.DataFrame({"a": np.arange(24.0), "b": np.ones(24), "c": np.ones(24)})
    rebuilt = live.copy()
    rebuilt["a"] = live["a"].shift(1)                       # built on the wrong hour: every hour differs, the first is one-sided
    rebuilt["b"] = live["b"] + 0.001                        # rounding: below tolerance
    rebuilt.loc[rebuilt.index[5], "c"] = np.nan             # a value only the live run had
    res = parity.compare(live, rebuilt).set_index("feature")
    assert res.loc["a", "hours_differ"] == 24 and res.loc["b", "hours_differ"] == 0 and res.loc["c", "hours_differ"] == 1


def test_a_feature_the_rebuild_lacks_differs_everywhere():
    live = pd.DataFrame({"a": np.ones(24), "z": np.ones(24)})
    res = parity.compare(live, live[["a"]]).set_index("feature")
    assert res.loc["z", "hours_differ"] == 24


def test_record_and_read_back_keep_one_copy_per_day(tmp_path):
    path = tmp_path / "live_features.csv"
    f = _rows(x=np.arange(24.0), y=np.zeros(24), unused=np.ones(24))
    seen = pd.Timestamp("2026-12-07 10:30", tz="UTC")
    assert parity.record(f, ["x", "y", "missing"], pd.Timestamp("2026-12-08", tz="Europe/Brussels"), seen, out=path) \
        == {"hours": 24, "features": 2}
    parity.record(f, ["x", "y"], pd.Timestamp("2026-12-08"), seen, out=path)              # a rerun replaces the day
    back = parity.logged(pd.Timestamp("2026-12-08"), path)
    assert len(pd.read_csv(path)) == 24 and list(back.columns) == ["x", "y"]
    assert back.attrs["seen_at_utc"] == seen and back.index.equals(f.index)
    assert parity.logged(pd.Timestamp("2026-12-09"), path).empty


def test_check_without_a_record_says_so(tmp_path):
    res = parity.check(pd.DataFrame(), pd.Timestamp("2026-12-08"), live_path=tmp_path / "none.csv", out=tmp_path / "p.csv")
    assert res["checked"] is False and "no live features" in res["reason"]


def test_a_day_across_the_clock_change_maps_to_its_calendar_day():
    day = pd.Timestamp("2026-03-30", tz="Europe/Brussels") - pd.DateOffset(days=1)
    assert parity._naive(day) == pd.Timestamp("2026-03-29")


def _log(days, **features):
    """A parity log: feature -> the days it differs on; days without any difference get the `(none)` row check() writes."""
    rows = [(d, f) for f, hit in features.items() for d in hit]
    rows += [(d, parity.NO_DIFFERENCE) for d in days if d not in {x for x, _ in rows}]
    return pd.DataFrame(rows, columns=["delivery_day", "feature"])


def test_the_rule_counts_checked_days_and_only_the_first_fourteen():
    days = [str(d.date()) for d in pd.date_range("2026-12-24", periods=16)]
    v = parity.verdict(_log(days, a=days[:3], b=days[:2], c=days[12:16]))        # c: 2 of its 4 days are inside the 14
    assert v == {"days_checked": 16, "defects": ["a"], "decided": True}
    assert parity.verdict(_log(days[:5]))["decided"] is False


def test_a_day_without_a_difference_is_logged_as_checked(tmp_path, monkeypatch):
    day = pd.Timestamp("2026-12-08")
    f = _rows(x=np.arange(24.0) / 7)
    parity.record(f, ["x"], day, pd.Timestamp("2026-12-07 10:30", tz="UTC"), out=tmp_path / "live.csv")
    monkeypatch.setattr(parity, "rebuild", lambda *a, **k: f)
    for _ in range(2):                                                             # a rerun does not count the day twice
        res = parity.check(f, day, tmp_path / "live.csv", tmp_path / "p.csv")
    assert res["checked"] and res["differ"] == 0 and res["days_checked"] == 1
    monkeypatch.setattr(parity, "rebuild", lambda *a, **k: f.assign(x=f["x"] + 1))
    res = parity.check(f, day, tmp_path / "live.csv", tmp_path / "p.csv")
    assert res["differ"] == 1 and pd.read_csv(tmp_path / "p.csv")["feature"].tolist() == ["x"]


def test_only_the_last_days_are_kept(tmp_path):
    for d in pd.date_range("2026-12-01", periods=6):
        parity.record(_rows(str(d.date()), x=np.ones(24)), ["x"], d, pd.Timestamp("2026-12-01", tz="UTC"), out=tmp_path / "l.csv")
    kept = sorted(pd.read_csv(tmp_path / "l.csv")["delivery_day"].unique())
    assert kept == ["2026-12-04", "2026-12-05", "2026-12-06"]
