"""The guard's two answers: is tomorrow's live forecast out, and has this week's retrain already happened (src/schedule_guard.py)."""
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src import schedule_guard as G

WORKFLOW = (Path(__file__).resolve().parents[1] / ".github/workflows/next_day_forecast.yml").read_text(encoding="utf-8")


def published(tmp_path, *trained):
    p = tmp_path / "forecast_next_day.csv"
    p.write_text("timestamp_utc,model_trained_until\n" + "".join(f"2026-12-21 23:00:00+00:00,{t}\n" for t in trained), encoding="utf-8")
    return p


@pytest.mark.parametrize(("now", "fresh"), [
    ("2026-12-21T03:00", False),       # Monday on time, models from last Sunday: retrain
    ("2026-12-14T18:52", True),        # the late schedule of 14 Dec, after the catch-up run had retrained that morning
    ("2026-12-14T23:30", True),        # later still: already Tuesday in Brussels
])
def test_a_late_monday_schedule_does_not_retrain_twice(tmp_path, now, fresh):
    p = published(tmp_path, "2026-12-13", "2026-12-13")
    assert G.models_fresh(datetime.fromisoformat(now).replace(tzinfo=UTC), p) is fresh


def test_a_midweek_retrain_does_not_replace_the_weekly_one(tmp_path):
    assert not G.models_fresh(datetime(2026, 12, 21, 3, tzinfo=UTC), published(tmp_path, "2026-12-16"))


def test_an_unknown_training_date_counts_as_not_fresh(tmp_path):
    now = datetime(2026, 12, 21, 3, tzinfo=UTC)
    assert not G.models_fresh(now, tmp_path / "missing.csv")
    assert not G.models_fresh(now, published(tmp_path, "", "nan"))        # the naive backup has no model


def test_main_writes_both_answers(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    G.main()
    assert [ln.split("=")[0] for ln in out.read_text(encoding="utf-8").split()] == ["done", "fresh"]


def test_the_workflow_decides_the_retrain_in_one_place():
    monday = "github.event.schedule == '0 3 * * 1'"
    lines = [ln for ln in WORKFLOW.splitlines() if monday in ln]
    assert len(lines) == 2 and all(f"({monday} && needs.guard.outputs.fresh != 'true')" in ln for ln in lines)
    assert WORKFLOW.count("env.RETRAIN == 'true'") == 4 and '[ "$RETRAIN" = "true" ]' in WORKFLOW
