"""A7 (docs/research/2026-12-a7-repository-growth.md): a smaller back-test file, a drift record, fewer weekly figures."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import backtest_drift as D
from src import predictions_io as P

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = (ROOT / ".github/workflows/next_day_forecast.yml").read_text(encoding="utf-8")


def _backtest(seed: int = 0) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=24 * 90, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    actual = 100 + 30 * rng.standard_normal(len(idx))
    return pd.DataFrame({"delivery_day": idx.tz_convert(None).normalize().strftime("%Y-%m-%d"), "actual": actual,
                         "lightgbm": actual + rng.standard_normal(len(idx)), "ridge": actual + 2 * rng.standard_normal(len(idx)),
                         "prob_spike": rng.uniform(size=len(idx)), "hour": idx.hour,
                         "split": "cv"}, index=pd.Index(idx.astype(str), name="timestamp_utc"))


def test_the_backtest_is_written_to_the_cent_and_probabilities_to_four_decimals(tmp_path):
    p = _backtest()
    before = p.copy()
    P.write(p, tmp_path / "p.csv")
    back = pd.read_csv(tmp_path / "p.csv", index_col=0)
    assert np.allclose(back["lightgbm"], p["lightgbm"], atol=0.005 + 1e-9)
    assert np.allclose(back["prob_spike"], p["prob_spike"], atol=0.00005 + 1e-12)
    assert (back["lightgbm"] * 100).sub((back["lightgbm"] * 100).round()).abs().max() < 1e-6
    assert back["hour"].tolist() == p["hour"].tolist()                                     # integers untouched
    pd.testing.assert_frame_equal(p, before)                                               # the caller's frame is not changed


def test_rounding_halves_the_file_or_better(tmp_path):
    p = _backtest()
    p.to_csv(tmp_path / "full.csv", index_label="timestamp_utc")
    P.write(p, tmp_path / "rounded.csv")
    assert (tmp_path / "rounded.csv").stat().st_size < 0.6 * (tmp_path / "full.csv").stat().st_size


def test_no_pipeline_module_writes_the_backtest_around_the_helper():
    direct = re.compile(r'to_csv\([^)]*"predictions\.csv"')
    offenders = [p.relative_to(ROOT).as_posix() for p in (ROOT / "src").glob("*.py")
                 if p.name != "predictions_io.py" and direct.search(p.read_text(encoding="utf-8"))]
    assert not offenders, f"write reports/predictions.csv with src.predictions_io.write: {offenders}"


def test_drift_counts_the_months_that_moved_and_leaves_the_rest_alone():
    before = _backtest()
    after = before.copy()
    feb = after["delivery_day"].str.startswith("2025-02")
    after.loc[feb, "lightgbm"] += 3.0
    after.loc[after.index[:5], "ridge"] += 0.001                                           # below half a cent: not a move
    r = D.compare(before, after)
    assert r["months_shared"] == 3 and r["lightgbm_months_moved"] == 1
    assert r["lightgbm_max_change"] == 3.0 and r["lightgbm_median_change"] == 3.0
    assert r["ridge_months_moved"] == 0
    assert r["lightgbm_cv_mae_after"] > r["lightgbm_cv_mae_before"]


def test_drift_rows_append_and_a_missing_backtest_records_nothing(tmp_path):
    b = tmp_path / "before.csv"
    a = tmp_path / "after.csv"
    out = tmp_path / "drift.csv"
    assert D.record(b, a, "unknown", out) is None and not out.exists()
    P.write(_backtest(), b)
    P.write(_backtest(), a)
    D.record(b, a, "false", out)
    D.record(b, a, "true", out)
    d = pd.read_csv(out)
    assert len(d) == 2 and d["code_changed"].tolist() == [False, True] and (d["lightgbm_months_moved"] == 0).all()
    assert {"cpu", "cpus", "date"} <= set(d.columns)


def test_the_workflow_runs_the_drift_check_and_commits_its_record():
    assert "python -m src.backtest_drift --before" in WORKFLOW
    assert 'cp reports/predictions.csv "$RUNNER_TEMP/predictions_before.csv"' in WORKFLOW
    assert "reports/backtest_drift.csv" in WORKFLOW
    i, j = WORKFLOW.index("Keep the old back-test"), WORKFLOW.index("python -m src.run_all --skip-ingest --plus")
    assert i < j < WORKFLOW.index("python -m src.backtest_drift")                          # saved before, compared after


def test_weekly_retrains_hold_back_only_the_figures_and_samples():
    held = re.search(r"for held in (.+?); do git reset", WORKFLOW).group(1).split()
    assert held == ["reports/figures", "'reports/*_sample.csv'", "reports/res_error_vs_price_error.csv"]
    assert '"$(date -u +%-d)" -gt 7' in WORKFLOW                                            # published in the first week of a month
    # nothing the daily run commits is held back
    loop = re.search(r"for f in (reports/band_log\.csv.+?); do", WORKFLOW).group(1).split()
    assert not [f for f in loop if f.startswith("reports/figures") or f.endswith("_sample.csv")]
