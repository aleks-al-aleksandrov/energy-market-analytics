"""Are the models older than a week? (A6: the Monday retrain must not depend on GitHub starting its schedule on time.)

The Monday 03:00 UTC schedule retrains the models. GitHub's schedules ran 8-12 hours late in late November 2026 and can
be skipped altogether. So after the daily forecast is published, the workflow runs this check, and when the models are more
than `MAX_AGE_DAYS` old it starts a retrain run (workflow_dispatch with retrain=true). The retrain runs after publishing on
purpose: it takes far longer than the gap between the forecast and the 11:30 deadline, so it must never delay a forecast.

The age comes from the newest published forecast (reports/forecast_next_day.csv, column model_trained_until, the last
delivery day in the training data), so nothing is unpickled.

    python -m src.model_age          # exit 0 when a retrain is due, 1 when not; prints the reason
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src import config as C

MAX_AGE_DAYS = 7          # a weekly retrain trains through Sunday or Monday; 8 days old means a Monday was missed


def trained_until(path: Path | None = None) -> pd.Timestamp | None:
    path = path or C.REPORTS / "forecast_next_day.csv"
    if not path.exists():
        return None
    nd = pd.read_csv(path, usecols=lambda c: c == "model_trained_until")
    if nd.empty or "model_trained_until" not in nd:
        return None
    t = pd.to_datetime(nd["model_trained_until"].dropna().astype(str), errors="coerce").dropna()
    return None if t.empty else t.max().normalize()


def retrain_due(today: pd.Timestamp | None = None, path: Path | None = None, max_age_days: int = MAX_AGE_DAYS) -> tuple[bool, str]:
    """(due, reason). No forecast or no training date (a backup forecast) is not a reason to retrain from here."""
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz="Europe/Brussels")
    today = (today.tz_localize(None) if today.tzinfo else today).normalize()
    t = trained_until(path)
    if t is None:
        return False, "no training date in the published forecast"
    age = (today - t).days
    if age > max_age_days:
        return True, f"models trained until {t.date()}, {age} days ago (more than {max_age_days})"
    return False, f"models trained until {t.date()}, {age} days ago"


def main() -> int:
    due, why = retrain_due()
    print(("retrain due: " if due else "no retrain needed: ") + why)
    return 0 if due else 1


if __name__ == "__main__":
    sys.exit(main())
