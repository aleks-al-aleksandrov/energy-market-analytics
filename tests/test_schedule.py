"""The run's schedule survives the clock change (summer time from 28 March 2027).

The external jobs (src/settings.py Schedule, docs/ops/external-trigger.md) run in Brussels wall-clock time all year. GitHub's
backup crons run in UTC, so in summer they fire an hour later in Brussels; each must still publish before the reliability
deadline, and the watchdog's must still land inside its window. Every check runs on a winter and on a summer day.
"""
import re
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pytest

from src import ops_issues as O
from src.settings import SETTINGS

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
BRUSSELS = O.GATE_TZ
S = SETTINGS.schedule
SEASONS = [date(2027, 1, 13), date(2027, 7, 14)]          # CET and CEST
DAILY_CRON = re.compile(r'cron:\s*"(\d+) (\d+) \* \* \*"')


def at(t: time, minutes: int) -> time:
    return (datetime.combine(date(2027, 1, 1), t) + timedelta(minutes=minutes)).time()


GATE = time(SETTINGS.gate.hour)
LAST_CHANCE = at(GATE, -SETTINGS.run.last_chance_minutes)            # from here a run publishes whatever it has
DEADLINE = at(GATE, -SETTINGS.reliability.margin_minutes)            # on time for the reliability target


def daily_crons(name: str) -> list[time]:
    """The workflow's every-day crons, as UTC times (the Monday retrain is weekly and not matched)."""
    return [time(int(h), int(m)) for m, h in DAILY_CRON.findall((WORKFLOWS / name).read_text(encoding="utf-8"))]


def brussels(utc_t: time, day: date) -> time:
    return datetime.combine(day, utc_t, tzinfo=UTC).astimezone(BRUSSELS).time()


def test_the_external_forecast_jobs_publish_before_the_deadline():
    for t in map(O.hhmm, S.forecast):
        assert LAST_CHANCE <= t, f"{t} is before the last chance {LAST_CHANCE}: the run may wait instead of publishing"
        assert at(t, S.run_minutes) <= DEADLINE, f"a run started at {t} may finish after the {DEADLINE} deadline"


def test_the_watchdog_checks_after_the_retry_and_well_before_gate_closure():
    retry_done = at(max(map(O.hhmm, S.forecast)), S.run_minutes)
    assert retry_done <= O.hhmm(S.watch_from) <= O.hhmm(S.watchdog) < GATE
    assert at(O.hhmm(S.watchdog), 60) <= GATE, "the owner needs an hour to act before gate closure"


@pytest.mark.parametrize("day", SEASONS, ids=["winter", "summer"])
def test_the_forecast_backup_crons_publish_on_time_in_both_seasons(day):
    crons = daily_crons("next_day_forecast.yml")
    assert crons, "no daily backup cron found"
    for c in crons:
        t = brussels(c, day)
        assert LAST_CHANCE <= t and at(t, S.run_minutes) <= DEADLINE, f"cron {c} UTC is {t} in Brussels on {day}"


@pytest.mark.parametrize("day", SEASONS, ids=["winter", "summer"])
def test_the_watchdog_backup_cron_lands_inside_its_window_in_both_seasons(day):
    crons = daily_crons("watchdog.yml")
    assert crons
    for c in crons:
        assert O.in_watch_window(datetime.combine(day, c, tzinfo=UTC)), f"cron {c} UTC on {day}"
