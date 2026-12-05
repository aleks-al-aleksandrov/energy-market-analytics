"""Has tomorrow's live forecast already been published?  python -m src.schedule_guard

GitHub starts scheduled workflows late, sometimes by many hours: in late November 2026 the 08:00 UTC run started between
16:40 and 20:54 UTC on four days running, after the 12:00 CET gate closure, so those forecasts did not count as live and one
delivery day got no forecast at all. The workflow therefore has several earlier schedules; this check lets every run after
the first successful one stop at once. Standard library only, so it runs before any dependency is installed.

Prints `done=true` or `done=false` and appends the same line to $GITHUB_OUTPUT when that is set.
"""
from __future__ import annotations

import csv
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

LOG = Path(os.environ.get("EMA_HOME") or Path(__file__).resolve().parents[1]) / "reports" / "forecast_log.csv"
GATE_TZ = ZoneInfo("Europe/Brussels")


def delivery_day(now: datetime | None = None) -> str:
    """The day the next run forecasts: tomorrow in the market's time zone."""
    now = now or datetime.now(UTC)
    return (now.astimezone(GATE_TZ).date() + timedelta(days=1)).isoformat()


def live_forecast_exists(day: str, log: Path = LOG) -> bool:
    if not log.exists():
        return False
    with log.open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("delivery_day") == day and str(r.get("is_live", "")).lower() == "true"]
    return len(rows) >= 23                     # a full day (23 hours on the spring DST day)


def main() -> None:
    day = delivery_day()
    done = live_forecast_exists(day)
    line = f"done={'true' if done else 'false'}"
    print(f"{line}  (delivery day {day})")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


if __name__ == "__main__":
    main()
