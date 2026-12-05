"""Reliability target (ADR-0003 #17): 98 % of days live before 11:30 Brussels on D-1, rolling 30 days."""
import pandas as pd

from src import slo


def _log(days, at="09:00", hours=24, live=True):
    rows = []
    for d in days:
        gen = pd.Timestamp(d) - pd.Timedelta(days=1) + pd.Timedelta(at + ":00")     # UTC on D-1
        rows += [{"delivery_day": d, "is_live": live, "generated_at_utc": str(gen.tz_localize("UTC"))} for _ in range(hours)]
    return pd.DataFrame(rows)


NOW = pd.Timestamp("2026-12-05 12:00", tz="UTC")          # after the 6 Dec deadline (10:30 UTC on 5 Dec)


def test_all_on_time():
    days = [str(d.date()) for d in pd.date_range(end="2026-12-06", periods=30)]
    r = slo.compute(_log(days), NOW)
    assert r["days"] == 30 and r["met"] == 30 and r["status"] == "ok" and r["missed_days"] == []


def test_late_missing_and_partial_days_are_misses():
    days = [str(d.date()) for d in pd.date_range(end="2026-12-06", periods=30)]
    fl = pd.concat([_log(days[:27]), _log([days[27]], at="10:45"),          # after 11:30 Brussels (10:30 UTC in winter)
                    _log([days[28]], hours=12)])                              # half a day; days[29] has nothing
    r = slo.compute(fl, NOW)
    assert r["met"] == 27 and r["status"] == "missed" and r["missed_days"] == days[27:]


def test_tomorrow_counts_only_after_its_deadline():
    days = [str(d.date()) for d in pd.date_range(end="2026-12-05", periods=29)]
    early = pd.Timestamp("2026-12-05 08:00", tz="UTC")
    r = slo.compute(_log(days), early)
    assert r["days"] == 29 and r["status"] == "ok"                           # 6 Dec not yet due


def test_the_window_starts_with_the_record():
    r = slo.compute(_log(["2026-12-05", "2026-12-06"]), NOW)
    assert r["days"] == 2 and r["share"] == 1.0
    assert slo.compute(pd.DataFrame(), NOW)["status"] == "no data"


def test_summer_deadline_follows_the_clock():
    assert slo.deadline("2027-07-01") == pd.Timestamp("2027-06-30 09:30", tz="UTC")
