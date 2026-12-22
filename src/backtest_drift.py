"""How far a retrain moved the past back-test (A7c, docs/research/2026-12-a7-repository-growth.md).

A walk-forward prediction for a past month should not change when a retrain runs the same code on the same data. On
16 -> 23 Nov 2026 it did: LightGBM moved in 8 of 28 whole months (median 1.8 EUR/MWh) with no code or dependency change,
while repeat runs on one machine were identical. The suspect is the runner's CPU. One row per retrain, with the CPU and
whether the code changed, settles it over a few weeks. Report only: it never stops a run.

    python -m src.backtest_drift --before <old predictions.csv> [--after reports/predictions.csv] [--code-changed true]
"""
from __future__ import annotations

import argparse
import logging
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

log = logging.getLogger("backtest_drift")
TOL = 0.005                    # half a cent: the file is rounded to the cent (src/predictions_io.py)
MODELS = ("lightgbm", "ridge", "mlp", "ensemble", "q50", "q10_cal", "q90_cal")


def compare(before: pd.DataFrame, after: pd.DataFrame) -> dict:
    """Months and hours of the shared back-test that moved by more than half a cent, per model, and LightGBM's CV MAE."""
    shared = before.index.intersection(after.index)
    b, a = before.loc[shared], after.loc[shared]
    month = pd.PeriodIndex(pd.to_datetime(a["delivery_day"]), freq="M")
    out: dict = {"hours_shared": len(shared), "months_shared": int(month.nunique())}
    for m in MODELS:
        if m not in b or m not in a:
            continue
        d = (a[m] - b[m]).abs()
        moved = d > TOL
        out[f"{m}_months_moved"] = int(moved.groupby(month).any().sum())
        out[f"{m}_max_change"] = round(float(d.max()), 2) if len(d) else 0.0
        out[f"{m}_median_change"] = round(float(d[moved].median()), 2) if moved.any() else 0.0
    if {"lightgbm", "actual", "split"} <= set(a.columns) and "lightgbm" in b:
        cv = (a["split"] == "cv") & a["actual"].notna()
        out["lightgbm_cv_mae_before"] = round(float((b.loc[cv, "lightgbm"] - a.loc[cv, "actual"]).abs().mean()), 4)
        out["lightgbm_cv_mae_after"] = round(float((a.loc[cv, "lightgbm"] - a.loc[cv, "actual"]).abs().mean()), 4)
    return out


def cpu() -> str:
    """The CPU model, as Linux reports it (GitHub runners); platform.processor() elsewhere."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def record(before: Path, after: Path, code_changed: str, out: Path) -> dict | None:
    if not before.exists() or not after.exists():
        log.warning("no back-test to compare (%s, %s): nothing recorded", before.exists(), after.exists())
        return None
    row = {"date": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"), "cpu": cpu(), "cpus": os.cpu_count(),
           "code_changed": code_changed,
           **compare(pd.read_csv(before, index_col=0), pd.read_csv(after, index_col=0))}
    df = pd.DataFrame([row])
    if out.exists():
        df = pd.concat([pd.read_csv(out), df], ignore_index=True)
    df.to_csv(out, index=False)
    moved = row.get("lightgbm_months_moved", np.nan)
    line = (f"back-test drift: LightGBM moved in {moved} of {row['months_shared']} past months "
            f"(max {row.get('lightgbm_max_change', np.nan)} EUR/MWh), code changed: {code_changed}, CPU: {row['cpu']}")
    log.info(line)
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(f"- {line}\n")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, default=None)
    ap.add_argument("--code-changed", default="unknown", choices=("true", "false", "unknown"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    record(a.before, a.after or C.REPORTS / "predictions.csv", a.code_changed, C.REPORTS / "backtest_drift.csv")


if __name__ == "__main__":
    main()
