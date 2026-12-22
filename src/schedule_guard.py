"""Has tomorrow's live forecast already been published?  python -m src.schedule_guard

GitHub starts scheduled workflows late, sometimes by many hours: in late November 2026 the 08:00 UTC run started between
16:40 and 20:54 UTC on four days running, after the 12:00 CET gate closure, so those forecasts did not count as live and one
delivery day got no forecast at all. The workflow therefore has several earlier schedules; this check lets every run after
the first successful one stop at once. Standard library only, so it runs before any dependency is installed.

It also answers whether the weekly retrain has already happened: `fresh=true` when the published forecast comes from models
trained through yesterday or the day before. On 14 Dec 2026 GitHub started the Monday 03:00 UTC retrain at 18:52, ten hours
after the catch-up run (src/model_age.py) had retrained, and spent 47 minutes training the same models again.

Prints `done=...` and `fresh=...` and appends the same lines to $GITHUB_OUTPUT when that is set.
"""
from __future__ import annotations

import csv
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

LOG = Path(os.environ.get("EMA_HOME") or Path(__file__).resolve().parents[1]) / "reports" / "forecast_log.csv"
NEXT_DAY = LOG.with_name("forecast_next_day.csv")
GATE_TZ = ZoneInfo("Europe/Brussels")
FRESH_DAYS = 2             # a retrain trains through yesterday; two days allows a late run that starts after midnight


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


def models_fresh(now: datetime | None = None, path: Path = NEXT_DAY) -> bool:
    """Were the models behind the published forecast trained within the last FRESH_DAYS days? Unknown counts as no."""
    if not path.exists():
        return False
    trained = set()
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                trained.add(date.fromisoformat((r.get("model_trained_until") or "")[:10]))
            except ValueError:             # a backup forecast has no training date
                continue
    today = (now or datetime.now(UTC)).astimezone(GATE_TZ).date()
    return bool(trained) and today - max(trained) <= timedelta(days=FRESH_DAYS)


def main() -> None:
    day = delivery_day()
    lines = [f"done={'true' if live_forecast_exists(day) else 'false'}", f"fresh={'true' if models_fresh() else 'false'}"]
    print("  ".join(lines) + f"  (delivery day {day})")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
