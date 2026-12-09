"""Ops issues that open and close themselves:  python -m src.ops_issues {watchdog,daily} [--apply] [--force]

The watchdog and the daily run open a GitHub issue when the owner has to act. Until December 2026 nothing closed them, so a
false alarm stayed open and an old issue could not tell whether its problem was still there. Each issue now closes itself,
with a comment that says why, once its condition has cleared:

    No live forecast for D yet        opened by the watchdog; closed once D's live forecast is in reports/forecast_log.csv
    Reliability target missed (...)   opened by the daily run from reports/slo.json; closed when the share is back on target
    Live alarm: re-test needed        opened by the daily run from reports/live_alarm.json; closed when the alarm says watch
                                      or ok

The watchdog checks only inside its window, from SETTINGS.schedule.watch_from to gate closure (Brussels time, on D-1).
GitHub starts its backup schedule late, sometimes by many hours: on 7 Dec 2026 it ran at 23:18 UTC, just after midnight in
Brussels, checked a delivery day whose forecast was not due until the next morning, and opened a false alarm.

A dry run unless --apply: it lists the open issues and prints what it would do, so a local run never changes them.
Standard library only (the watchdog workflow installs nothing); it talks to GitHub through the gh CLI.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from src.schedule_guard import LOG, delivery_day, live_forecast_exists
from src.settings import SETTINGS

REPORTS = LOG.parent
GATE_TZ = ZoneInfo(SETTINGS.gate.tz)
MISSING = re.compile(r"^No live forecast for (\d{4}-\d{2}-\d{2}) yet$")
SLO_PREFIX, ALARM_PREFIX = "Reliability target missed", "Live alarm"
SLO_TITLE = (f"{SLO_PREFIX} ({100 * SETTINGS.reliability.target:.0f} % on time, rolling "
             f"{SETTINGS.reliability.window_days} days)")
ALARM_TITLE = "Live alarm: re-test needed"
DEADLINE = (datetime.combine(datetime(2000, 1, 1), time(SETTINGS.gate.hour))
            - timedelta(minutes=SETTINGS.reliability.margin_minutes)).strftime("%H:%M")

Issue = dict[str, Any]          # {"number": int, "title": str}, as `gh issue list --json number,title` gives them


@dataclass(frozen=True)
class Action:
    kind: str                   # "open" or "close"
    title: str
    body: str                   # the new issue's text, or the closing comment
    number: int | None = None   # the issue to close


def hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def in_watch_window(now: datetime) -> bool:
    """From SETTINGS.schedule.watch_from until gate closure, Brussels wall-clock time."""
    t = now.astimezone(GATE_TZ).time()
    return hhmm(SETTINGS.schedule.watch_from) <= t < time(SETTINGS.gate.hour)


def missing_day(title: str) -> str | None:
    m = MISSING.match(title.strip())
    return m.group(1) if m else None


def close_answered(issues: list[Issue], has_forecast: Callable[[str], bool]) -> list[Action]:
    """Close every "No live forecast for D yet" whose day now has its live forecast."""
    out = []
    for i in issues:
        d = missing_day(str(i["title"]))
        if d is not None and has_forecast(d):
            out.append(Action("close", str(i["title"]), f"Closed automatically: the live forecast for {d} is now in "
                              "reports/forecast_log.csv.", int(i["number"])))
    return out


def watchdog(issues: list[Issue], now: datetime, has_forecast: Callable[[str], bool], force: bool = False) -> list[Action]:
    """Answered issues close; inside the window (or with force) a missing forecast for tomorrow opens one issue."""
    acts = close_answered(issues, has_forecast)
    if not (force or in_watch_window(now)):
        return acts
    day = delivery_day(now)
    if has_forecast(day) or any(missing_day(str(i["title"])) == day for i in issues):
        return acts
    at = now.astimezone(GATE_TZ).strftime("%H:%M %Z")
    acts.append(Action("open", f"No live forecast for {day} yet",
                       f"The watchdog found no complete live forecast for delivery day {day} in reports/forecast_log.csv "
                       f"at {at} (Brussels). Gate closure is 12:00 Brussels time. Check the latest next-day-forecast run, "
                       "or dispatch one with force. See reports/run_manifest.json and docs/ops/quality.md. This issue "
                       "closes itself once the forecast is published."))
    return acts


def daily(issues: list[Issue], has_forecast: Callable[[str], bool], slo: dict[str, Any] | None,
          alarm: dict[str, Any] | None) -> list[Action]:
    """After the daily run: answered issues close, the reliability and live-alarm issues open or close with their state."""
    acts = close_answered(issues, has_forecast)
    slo, alarm = slo or {}, alarm or {}
    slo_open = [i for i in issues if str(i["title"]).startswith(SLO_PREFIX)]
    if slo.get("status") == "missed" and not slo_open:
        acts.append(Action("open", SLO_TITLE,
                           f"Live forecasts complete by {DEADLINE} Brussels on D-1: {slo.get('met')} of {slo.get('days')} "
                           f"days on time; missed: {', '.join(slo.get('missed_days') or [])}. See reports/slo.json and "
                           "reports/run_log.csv. This issue closes itself once the share is back on target."))
    elif slo.get("status") == "ok":
        acts += [Action("close", str(i["title"]), f"Closed automatically: back on target, {slo.get('met')} of "
                        f"{slo.get('days')} days on time (reports/slo.json).", int(i["number"])) for i in slo_open]
    alarm_open = [i for i in issues if str(i["title"]).startswith(ALARM_PREFIX)]
    state = alarm.get("status")
    if state == "retest" and not alarm_open:
        acts.append(Action("open", ALARM_TITLE,
                           f"The pre-set live alarm (src/live_alarm.py) says re-test: {alarm.get('reason', '')}. See "
                           "reports/live_alarm.json. A re-test follows the usual route: a rule fixed in advance, decided on "
                           "the walk-forward CV months. This issue closes itself when the alarm no longer says re-test."))
    elif state in ("watch", "ok"):
        acts += [Action("close", str(i["title"]), f"Closed automatically: the live alarm now says {state} "
                        f"({alarm.get('reason', '')}); see reports/live_alarm.json.", int(i["number"])) for i in alarm_open]
    return acts


# --- GitHub (gh CLI) ------------------------------------------------------------------------------------------------------
def _gh(args: list[str]) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def _repo(repo: str) -> list[str]:
    return ["--repo", repo] if repo else []


def open_issues(repo: str) -> list[Issue]:
    out = _gh(["issue", "list", *_repo(repo), "--state", "open", "--limit", "200", "--json", "number,title"])
    return list(json.loads(out))


def apply(actions: list[Action], repo: str) -> None:
    for a in actions:
        if a.kind == "open":
            _gh(["issue", "create", *_repo(repo), "--title", a.title, "--body", a.body])
        else:
            _gh(["issue", "close", str(a.number), *_repo(repo), "--comment", a.body])


def _report(name: str) -> dict[str, Any] | None:
    try:
        return dict(json.loads((REPORTS / name).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


def main(argv: list[str] | None = None) -> list[Action]:
    p = argparse.ArgumentParser(prog="python -m src.ops_issues", description="Open and close the ops issues.")
    p.add_argument("mode", choices=("watchdog", "daily"))
    p.add_argument("--apply", action="store_true", help="change the issues (default: only print what would be done)")
    p.add_argument("--force", action="store_true", help="watchdog: check even outside its window")
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    a = p.parse_args(argv)
    now = datetime.now(UTC)
    issues = open_issues(a.repo)
    if a.mode == "watchdog":
        if not (a.force or in_watch_window(now)):
            print(f"{now.astimezone(GATE_TZ):%H:%M %Z} is outside the watchdog window "
                  f"({SETTINGS.schedule.watch_from} to {SETTINGS.gate.hour}:00 Brussels): no forecast check")
        acts = watchdog(issues, now, live_forecast_exists, a.force)
    else:
        acts = daily(issues, live_forecast_exists, _report("slo.json"), _report("live_alarm.json"))
    for x in acts:
        print(f"{'' if a.apply else 'would '}{x.kind} {'#' + str(x.number) + ' ' if x.number else ''}{x.title}")
    if not acts:
        print("nothing to change")
    if a.apply:
        apply(acts, a.repo)
    return acts


if __name__ == "__main__":
    main()
