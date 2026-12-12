"""Ops issues open and close themselves (src/ops_issues.py), and the watchdog stays quiet outside its window."""
from datetime import UTC, datetime

import pytest

from src import ops_issues as O

SLO_OPEN = {"number": 32, "title": "Reliability target missed (98 % on time, rolling 30 days)"}
ALARM_OPEN = {"number": 21, "title": "Live alarm: re-test needed"}
BRIEF = {"number": 27, "title": "Daily brief"}


def utc(s):
    return datetime.fromisoformat(s).replace(tzinfo=UTC)


def has(*days):
    return lambda d: d in days


@pytest.mark.parametrize("when,inside", [
    ("2026-12-09 09:40", True),     # 10:40 CET: the external trigger
    ("2026-12-09 09:45", True),     # 10:45 CET: the backup cron on time
    ("2026-12-09 09:29", False),    # 10:29 CET: before the window, the retry may still be running
    ("2026-12-09 11:00", False),    # 12:00 CET: gate closure
    ("2026-12-07 23:18", False),    # 00:18 CET on 8 Dec: the late backup run that opened a false alarm
    ("2027-07-14 09:45", True),     # 11:45 CEST: the backup cron in summer
    ("2027-07-14 10:05", False),    # 12:05 CEST: after gate closure
])
def test_the_window_is_brussels_wall_clock_time(when, inside):
    assert O.in_watch_window(utc(when)) is inside


def test_a_run_started_hours_late_opens_no_false_alarm():
    # 7 Dec 2026, 23:18 UTC: the delivery day is then 9 Dec, whose forecast is only due on the morning of 8 Dec
    assert O.watchdog([BRIEF], utc("2026-12-07 23:18"), has()) == []


def test_inside_the_window_a_missing_forecast_opens_one_issue():
    acts = O.watchdog([BRIEF], utc("2026-12-09 09:40"), has("2026-12-09"))
    assert [(a.kind, a.title) for a in acts] == [("open", "No live forecast for 2026-12-10 yet")]
    assert "10:40 CET" in acts[0].body and "closes itself" in acts[0].body
    again = [BRIEF, {"number": 60, "title": "No live forecast for 2026-12-10 yet"}]
    assert O.watchdog(again, utc("2026-12-09 09:45"), has("2026-12-09")) == []          # never a duplicate


def test_force_checks_outside_the_window():
    acts = O.watchdog([], utc("2026-12-09 06:00"), has(), force=True)
    assert [a.title for a in acts] == ["No live forecast for 2026-12-10 yet"]


def test_a_published_forecast_closes_its_issue_and_only_that_one():
    issues = [BRIEF, {"number": 49, "title": "No live forecast for 2026-12-09 yet"},
              {"number": 61, "title": "No live forecast for 2026-12-12 yet"}]
    acts = O.watchdog(issues, utc("2026-12-09 15:00"), has("2026-12-09"))     # outside the window: closing still runs
    assert [(a.kind, a.number) for a in acts] == [("close", 49)]
    assert "2026-12-09" in acts[0].body


def test_the_daily_run_opens_and_closes_the_reliability_issue():
    missed = {"status": "missed", "met": 25, "days": 30, "missed_days": ["2026-11-28", "2026-12-04"]}
    acts = O.daily([BRIEF], has(), missed, None)
    assert [(a.kind, a.title) for a in acts] == [("open", O.SLO_TITLE)]
    assert O.SLO_TITLE == SLO_OPEN["title"]                     # the title the existing issue has
    assert "11:30 Brussels" in acts[0].body and "2026-11-28, 2026-12-04" in acts[0].body
    assert O.daily([BRIEF, SLO_OPEN], has(), missed, None) == []                          # already open
    back = O.daily([BRIEF, SLO_OPEN], has(), {"status": "ok", "met": 30, "days": 30}, None)
    assert [(a.kind, a.number) for a in back] == [("close", 32)] and "30 of 30" in back[0].body
    assert O.daily([SLO_OPEN], has(), {"status": "no data"}, None) == []


@pytest.mark.parametrize("state,expected", [("watch", [("close", 21)]), ("ok", [("close", 21)]),
                                            ("retest", []), ("collecting", []), (None, [])])
def test_the_alarm_issue_closes_only_when_the_alarm_leaves_retest(state, expected):
    alarm = {"status": state, "reason": "coverage 76 %"} if state else None
    acts = O.daily([ALARM_OPEN, BRIEF], has(), None, alarm)
    assert [(a.kind, a.number) for a in acts] == expected


def test_the_alarm_opens_its_issue_once():
    alarm = {"status": "retest", "reason": "coverage 65.1 % below 71 %"}
    acts = O.daily([BRIEF], has(), None, alarm)
    assert [(a.kind, a.title) for a in acts] == [("open", "Live alarm: re-test needed")]
    assert "coverage 65.1 %" in acts[0].body


def test_a_dry_run_only_reads(monkeypatch, capsys):
    calls = []

    def fake_gh(args):
        calls.append(args[:2])
        return '[{"number": 49, "title": "No live forecast for 2026-12-09 yet"}]' if args[:2] == ["issue", "list"] else ""

    monkeypatch.setattr(O, "_gh", fake_gh)
    monkeypatch.setattr(O, "live_forecast_exists", lambda d: True)
    acts = O.main(["watchdog", "--repo", "o/r"])
    assert [(a.kind, a.number) for a in acts] == [("close", 49)]
    assert calls == [["issue", "list"]]                          # nothing created or closed
    assert "would close #49" in capsys.readouterr().out


def test_apply_closes_with_a_comment(monkeypatch):
    calls = []

    def fake_gh(args):
        calls.append(args)
        return '[{"number": 49, "title": "No live forecast for 2026-12-09 yet"}]' if args[:2] == ["issue", "list"] else ""

    monkeypatch.setattr(O, "_gh", fake_gh)
    monkeypatch.setattr(O, "live_forecast_exists", lambda d: True)
    O.main(["watchdog", "--repo", "o/r", "--apply"])
    close = [c for c in calls if c[:2] == ["issue", "close"]]
    assert len(close) == 1 and close[0][2] == "49" and "--comment" in close[0] and ["--repo", "o/r"] == close[0][3:5]
