"""Named steps and the run manifest (ADR-0003 #3, #14, #16)."""
import json

import pandas as pd
import pytest

from src import clock, steps


def _run(tmp_path, monkeypatch, name="predict_next_day", day="2026-12-06", run_id="7", **kw):
    monkeypatch.setenv("GITHUB_RUN_ID", run_id)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    return steps.Run(name, day, manifest=tmp_path / "m.json", run_log=tmp_path / "log.csv", **kw)


def _boom():
    raise KeyError("no such column")


def test_an_optional_failure_is_recorded_and_the_run_goes_on(tmp_path, monkeypatch):
    with clock.frozen("2026-12-05 05:00"):
        r = _run(tmp_path, monkeypatch)
        assert r.step("adds", lambda a, b: a + b, 1, 2) == 3
        assert r.step("extra", _boom) is None
        m = r.finish()
    assert m["status"] == "degraded"
    s = {x["name"]: x for x in m["parts"][0]["steps"]}
    assert s["adds"]["status"] == "ok" and s["extra"]["status"] == "failed" and s["extra"]["error_type"] == "KeyError"
    assert json.loads((tmp_path / "m.json").read_text())["run_id"] == "gh-7-1"
    assert steps.summary(m) == "2 steps: 1 ok, 1 failed (extra: KeyError)"


def test_a_required_failure_writes_the_manifest_then_raises(tmp_path, monkeypatch):
    with clock.frozen("2026-12-05 05:00"):
        r = _run(tmp_path, monkeypatch)
        with pytest.raises(KeyError):
            r.step("forecast", _boom, required=True)
    m = json.loads((tmp_path / "m.json").read_text())
    assert m["status"] == "failed"
    assert pd.read_csv(tmp_path / "log.csv")["status"].tolist() == ["failed"]


def test_time_budget_skips_extras_but_not_core_steps(tmp_path, monkeypatch):
    # gate closure for 6 Dec is 11:00 UTC on 5 Dec; the budget ends 60 minutes earlier
    with clock.frozen("2026-12-05 10:30"):
        r = _run(tmp_path, monkeypatch)
        assert r.step("shadow forecasts", lambda: "ran") is None
        assert r.step("model forecast", lambda: "ran", skippable=False) == "ran"
        m = r.finish()
    s = {x["name"]: x for x in m["parts"][0]["steps"]}
    assert s["shadow forecasts"]["status"] == "skipped" and "time budget" in s["shadow forecasts"]["detail"]["reason"]
    assert m["status"] == "ok"


def test_resume_skips_what_an_earlier_run_did_for_the_same_day(tmp_path, monkeypatch):
    with clock.frozen("2026-12-05 05:00"):
        first = _run(tmp_path, monkeypatch, run_id="1")
        first.step("ENTSOG gas flows", lambda: None)
        first.finish()
        again = _run(tmp_path, monkeypatch, run_id="2", resume=True)
        assert again.step("ENTSOG gas flows", lambda: "ran") is None
        assert again.step("model forecast", lambda: "ran", skippable=False) == "ran"     # core steps always run
        other_day = _run(tmp_path, monkeypatch, run_id="3", day="2026-12-07", resume=True)
        assert other_day.step("ENTSOG gas flows", lambda: "ran") == "ran"


def test_parts_of_one_workflow_run_share_the_manifest(tmp_path, monkeypatch):
    with clock.frozen("2026-12-05 05:00"):
        a = _run(tmp_path, monkeypatch, name="predict_next_day")
        a.step("forecast", lambda: None)
        a.note(model_used="ensemble")
        a.finish()
        b = _run(tmp_path, monkeypatch, name="montecarlo")
        b.step("simulate", _boom)
        m = b.finish()
        m2 = b.finish()                       # finishing twice keeps one copy of the rows
    assert [p["run_name"] for p in m["parts"]] == ["predict_next_day", "montecarlo"]
    assert m["status"] == m2["status"] == "degraded"
    assert len(pd.read_csv(tmp_path / "log.csv")) == 2
    md = steps.markdown(m)
    assert "| montecarlo | simulate | failed |" in md and "model_used = ensemble" in md


def test_a_backup_model_makes_the_run_degraded(tmp_path, monkeypatch):
    with clock.frozen("2026-12-05 05:00"):
        r = _run(tmp_path, monkeypatch)
        r.step("forecast", lambda: None)
        r.note(model_used="naive")
        assert r.finish()["status"] == "degraded"


def test_read_missing_manifest(tmp_path):
    assert steps.read(tmp_path / "none.json") == {} and steps.markdown({}) == "" and steps.summary(None) == ""
