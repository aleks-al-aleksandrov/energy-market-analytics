"""Input vintages record first-seen values and revisions; the scorecard's spike metric uses the top 5 % of hours."""
import numpy as np
import pandas as pd

from src import scorecard, vintage


def _snap(values):
    ts = pd.date_range("2026-12-01", periods=len(values), freq="h", tz="UTC")
    return pd.DataFrame({"series": "price_BG", "timestamp_utc": ts, "value": values})


def test_vintage_first_seen_and_revision():
    t1, t2 = pd.Timestamp("2026-12-02 05:00", tz="UTC"), pd.Timestamp("2026-12-03 05:00", tz="UTC")
    log = vintage.merge(pd.DataFrame(columns=vintage.COLUMNS), _snap([100.0, 110.0]), t1)
    assert list(log["revision"]) == [0, 0]
    snap2 = pd.concat([_snap([100.0, 115.0]), _snap([100.0, 115.0, 120.0]).iloc[[2]]])   # hour 1 revised, hour 2 new
    log = vintage.merge(log, snap2, t2)
    assert len(log) == 4
    rev = log[log["revision"] == 1]
    assert len(rev) == 1 and rev["value"].iloc[0] == 115.0 and rev["seen_at_utc"].iloc[0] == t2
    new = log[(log["revision"] == 0) & (log["seen_at_utc"] == t2)]
    assert len(new) == 1 and new["value"].iloc[0] == 120.0
    log2 = vintage.merge(log, snap2, t2 + pd.Timedelta(days=1))                         # nothing changed: nothing added
    assert len(log2) == len(log)


def test_vintage_snapshot_respects_window():
    idx = pd.date_range("2026-11-20", "2026-12-06", freq="h", tz="UTC", inclusive="left")
    h = pd.DataFrame({"price_BG": 1.0, "load_forecast": 2.0}, index=idx)
    d0, d1 = pd.Timestamp("2026-12-04 23:00", tz="UTC"), pd.Timestamp("2026-12-05 23:00", tz="UTC")
    s = vintage.snapshot(h, d0, d1)
    p, f = s[s.series == "price_BG"], s[s.series == "load_forecast"]
    assert p["timestamp_utc"].max() < d0 and p["timestamp_utc"].min() >= d0 - pd.Timedelta(days=7)
    assert f["timestamp_utc"].min() >= d0 and f["timestamp_utc"].max() < d1 and len(f) == 24


def test_scorecard_spike_metric():
    a = np.r_[np.full(95, 100.0), np.full(5, 500.0)]
    p = np.r_[np.full(95, 100.0), np.full(5, 300.0)]            # perfect except the five spike hours, each 200 too low
    m = scorecard.metrics(a, p, np.full(100, 100.0))
    assert np.isclose(m["spike_mae"], 200.0) and np.isclose(m["mae"], 10.0) and np.isclose(m["bias"], -10.0)
    assert np.isclose(m["spike_skill"], 1 - 200 / 400)
