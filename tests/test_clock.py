"""Clock and daylight-saving days (ADR-0003 #20): delivery day, day length, gate closure and the live rule."""
from datetime import datetime, timezone

import pandas as pd
import pytest

from src import clock, schedule_guard

# EU clock changes: 25 Oct 2026 (25 h), 28 Mar 2027 (23 h), 31 Oct 2027 (25 h)


@pytest.mark.parametrize("now_utc, expected", [
    ("2026-12-05 03:00", "2026-12-06"),
    ("2026-10-25 04:00", "2026-10-26"),      # run on the 25-hour day
    ("2027-03-27 04:00", "2027-03-28"),      # the day before the 23-hour day
    ("2027-03-28 04:00", "2027-03-29"),      # run on the 23-hour day: midnight + 24 h would give 29 Mar 01:00
    ("2027-10-31 04:00", "2027-11-01"),      # run on the 25-hour day: midnight + 24 h would give 31 Oct 23:00
    ("2027-03-27 23:30", "2027-03-29"),      # already 28 Mar in Brussels (00:30 CET)
])
def test_next_delivery_day_is_tomorrow_by_the_calendar(now_utc, expected):
    with clock.frozen(now_utc):
        d = clock.next_delivery_day()
    assert str(d.date()) == expected and d.hour == 0 and d.minute == 0


@pytest.mark.parametrize("day, hours", [("2027-03-28", 23), ("2027-10-31", 25), ("2026-10-25", 25), ("2026-12-06", 24)])
def test_day_length_and_bounds(day, hours):
    start, end = clock.day_bounds(day)
    assert clock.hours_in_day(day) == hours
    assert len(pd.date_range(start, end, freq="15min", inclusive="left")) == 4 * hours     # 92 / 100 quarter-hours
    assert start.tz_convert(clock.GATE_TZ).hour == 0 and end.tz_convert(clock.GATE_TZ).hour == 0


@pytest.mark.parametrize("delivery, gate_utc", [
    ("2027-03-28", "2027-03-27 11:00"),      # D-1 still on winter time: 12:00 CET
    ("2027-03-29", "2027-03-28 10:00"),      # D-1 is the change day, summer time by noon: 12:00 CEST
    ("2027-10-31", "2027-10-30 10:00"),      # 12:00 CEST
    ("2027-11-01", "2027-10-31 11:00"),      # D-1 is the change day, winter time by noon: 12:00 CET
    ("2026-12-06", "2026-12-05 11:00"),
])
def test_gate_closure_is_noon_brussels_wall_clock(delivery, gate_utc):
    assert clock.gate_closure(delivery) == pd.Timestamp(gate_utc, tz="UTC")
    assert clock.gate_closures(pd.Series([delivery])).iloc[0] == pd.Timestamp(gate_utc, tz="UTC")


def test_live_rule_around_gate_closure_on_a_dst_day(tmp_path, monkeypatch):
    from src import track_record
    monkeypatch.setattr(track_record, "LOG", tmp_path / "forecast_log.csv")
    idx = pd.date_range(*clock.day_bounds("2027-03-29"), freq="1h", inclusive="left")
    out = pd.DataFrame({"delivery_day": "2027-03-29", "forecast_eur_mwh": 100.0, "p10_eur_mwh": 80.0, "p90_eur_mwh": 120.0,
                        "spike_probability": 0.05, "model_trained_until": "2027-03-01", "price_gap_hours": 0}, index=idx)
    # 12:30 CEST on 28 Mar is after gate closure (the old rule put the cut-off at 13:00 CEST and counted it)
    track_record.append_forecast(out, pd.Timestamp("2027-03-28 10:30", tz="UTC"))
    log = pd.read_csv(tmp_path / "forecast_log.csv")
    assert len(log) == 24 and not log["is_live"].any()
    # 11:59 CEST counts
    track_record.append_forecast(out, pd.Timestamp("2027-03-28 09:59", tz="UTC"))
    assert pd.read_csv(tmp_path / "forecast_log.csv")["is_live"].all()


def test_is_live():
    assert clock.is_live(pd.Timestamp("2027-10-31 10:59", tz="UTC"), "2027-11-01")        # 11:59 CET
    assert not clock.is_live(pd.Timestamp("2027-10-31 11:00", tz="UTC"), "2027-11-01")


def test_schedule_guard_agrees_with_the_clock_every_hour_for_two_years():
    for t in pd.date_range("2026-01-01", "2027-12-31 23:00", freq="1h", tz="UTC"):
        guard = schedule_guard.delivery_day(datetime.fromtimestamp(t.timestamp(), tz=timezone.utc))
        assert guard == str(clock.next_delivery_day(t).date()), t


def test_ema_now_env_overrides_the_clock(monkeypatch):
    monkeypatch.setenv("EMA_NOW", "2027-03-28T04:00:00Z")
    assert str(clock.next_delivery_day().date()) == "2027-03-29"
    monkeypatch.delenv("EMA_NOW")
    assert clock.now() > pd.Timestamp("2026-01-01", tz="UTC")
