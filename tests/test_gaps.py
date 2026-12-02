"""Missing recent prices (src/gaps.py), price-month gap detection (src/ingest.py) and the daily schedule guard."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src import gaps, schedule_guard
from src.ingest import price_gap_hours


def _hourly(days=10, start="2026-11-20"):
    idx = pd.date_range(start, periods=24 * days, freq="h", tz="UTC")
    p = 100 + 10 * np.sin(np.arange(len(idx)) * 2 * np.pi / 24) + np.arange(len(idx)) / 24
    return pd.DataFrame({"price_BG": p, "price_RO": p + 1, "load_forecast": 1.0}, index=idx)


def test_recent_gap_hours_counts_missing_before_delivery():
    h = _hourly()
    d_start = h.index[-24]
    h.loc[d_start - pd.Timedelta(hours=30):d_start - pd.Timedelta(hours=1), "price_BG"] = np.nan
    assert gaps.recent_gap_hours(h, d_start, days=3) == 30
    assert gaps.recent_gap_hours(_hourly(), d_start, days=3) == 0


def test_fill_takes_same_hour_of_newest_day_with_a_price():
    h = _hourly()
    d_start = h.index[-24]
    gap = (h.index >= d_start - pd.Timedelta(days=2)) & (h.index < d_start)
    truth = h.copy()
    h.loc[gap, ["price_BG", "price_RO"]] = np.nan
    filled, n = gaps.fill_recent_gaps(h, d_start)
    assert n == 48 and filled.loc[gap, "price_BG"].notna().all()
    t = d_start - pd.Timedelta(hours=1)                 # two days missing -> value from three days before this hour
    assert filled.at[t, "price_BG"] == truth.at[t - pd.Timedelta(days=2), "price_BG"]
    assert filled.at[t, "price_RO"] == truth.at[t - pd.Timedelta(days=2), "price_RO"]
    assert filled.loc[~gap].equals(h.loc[~gap])         # nothing else touched, delivery day stays as it was
    assert h.loc[gap, "price_BG"].isna().all()          # the input frame is not modified


def test_price_gap_hours_handles_quarter_hours():
    s = pd.Timestamp("2026-11-01", tz="Europe/Sofia")
    e = s + pd.DateOffset(months=1)
    idx = pd.date_range(s.tz_convert("UTC"), e.tz_convert("UTC"), freq="15min", inclusive="left")
    df = pd.DataFrame({"p": 1.0}, index=idx)
    assert price_gap_hours(df, s, e) == 0
    df.loc[(df.index >= "2026-11-28") & (df.index < "2026-11-30"), "p"] = np.nan
    assert price_gap_hours(df, s, e) == 48
    assert price_gap_hours(pd.DataFrame(), s, e) == 30 * 24


def test_schedule_guard(tmp_path):
    assert schedule_guard.delivery_day(datetime(2026, 12, 2, 23, 30, tzinfo=timezone.utc)) == "2026-12-04"   # 00:30 CET
    assert schedule_guard.delivery_day(datetime(2026, 12, 2, 6, 0, tzinfo=timezone.utc)) == "2026-12-03"
    log = tmp_path / "forecast_log.csv"
    assert not schedule_guard.live_forecast_exists("2026-12-03", log)
    rows = ["timestamp_utc,delivery_day,is_live"] + [f"t{i},2026-12-03,{'True' if i < 24 else 'False'}" for i in range(30)]
    log.write_text("\n".join(rows))
    assert schedule_guard.live_forecast_exists("2026-12-03", log)
    log.write_text("\n".join(["timestamp_utc,delivery_day,is_live"] + [f"t{i},2026-12-03,False" for i in range(24)]))
    assert not schedule_guard.live_forecast_exists("2026-12-03", log)
