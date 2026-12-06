"""Recalibrating the top of the forecast: does a monotone layer on the ensemble's output cut the surge-hour error?

Pre-registered in docs/experiments/2026-12-surge-recalibration.md (rule written before any result).

    python -m src.experiments.surge_recal_experiment            # stage 1: production ensemble CV predictions (seconds)
    python -m src.experiments.surge_recal_experiment --preds P  # the same layers on another prediction file (stage 2)

Candidates on the ensemble output f (column `ada4` of reports/phase1_predictions.csv):
    base   f
    iso    f + g(f): isotonic fit of actual on f; outside the fitted range g keeps its edge value (never caps f)
    tail   f + b * max(f - k, 0): k = 90th percentile of fitted f, b = slope through the origin of (actual - f) on (f - k)
           over fitted hours with f > k, clipped to [0, 1]
Each scored month is fitted on every earlier hour of the file; with fewer than 6 earlier months the layer is the identity.
RULE (ADR-0002 surge rule, src.surge): CV 2024-07..2026-07 surge-hour MAE at least EUR 2 lower than base, DM p < 0.05 on the
surge hours, overall MAE at most EUR 0.10 worse; several pass -> lowest surge-hour MAE. Holdout and October reported only.

Writes reports/surge_recal.csv (window x variant), reports/surge_recal_fits.csv (per month) and reports/surge_recal_choice.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src import config as C
from src.surge import ALPHA, OVERALL_GUARD, SURGE_GAIN, surge_metrics

CV = pd.period_range("2024-07", "2026-07", freq="M")
REPORT = {"Holdout Aug - Oct 2026": pd.period_range("2026-08", "2026-10", freq="M"),
          "Surge Oct 2026": pd.period_range("2026-10", "2026-10", freq="M")}
CV_NAME = "CV Jul 2024 - Jul 2026"
CANDIDATES = ["iso", "tail"]
MIN_MONTHS = 6
KNOT_Q = 0.90
DOC = "docs/experiments/2026-12-surge-recalibration.md"


# ---------------------------------------------------------------------------------------------- layers
def fit_iso(f: np.ndarray, y: np.ndarray):
    """Return x -> x + g(x), with g = isotonic(actual on f) - f, held at its edge values outside the fitted range."""
    ir = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(f, y)
    lo, hi = float(np.min(f)), float(np.max(f))
    g_lo, g_hi = float(ir.predict([lo])[0] - lo), float(ir.predict([hi])[0] - hi)

    def apply(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        g = ir.predict(np.clip(x, lo, hi)) - np.clip(x, lo, hi)
        g = np.where(x > hi, g_hi, np.where(x < lo, g_lo, g))
        return x + g
    return apply


def fit_tail(f: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(k, b) of f + b * max(f - k, 0)."""
    k = float(np.quantile(f, KNOT_Q))
    up = f > k
    z, r = f[up] - k, (y - f)[up]
    b = float(np.dot(z, r) / np.dot(z, z)) if up.any() and np.dot(z, z) > 0 else 0.0
    return k, float(np.clip(b, 0.0, 1.0))


def apply_tail(x: np.ndarray, k: float, b: float) -> np.ndarray:
    x = np.asarray(x, float)
    return x + b * np.maximum(x - k, 0.0)


def walk_forward(d: pd.DataFrame, col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add `iso` and `tail` to d (fitted on earlier months only). Returns (d, per-month fits)."""
    d = d.copy()
    d["iso"], d["tail"] = d[col], d[col]
    month = pd.PeriodIndex(d["delivery_day"], freq="M")
    months = sorted(set(month))
    fits = []
    for i, m in enumerate(months):
        if i < MIN_MONTHS:
            fits.append(dict(month=str(m), fitted_months=i, k=np.nan, b=np.nan, layer="identity"))
            continue
        hist = month < m
        f, y = d.loc[hist, col].to_numpy(float), d.loc[hist, "actual"].to_numpy(float)
        cur = month == m
        x = d.loc[cur, col].to_numpy(float)
        d.loc[cur, "iso"] = fit_iso(f, y)(x)
        k, b = fit_tail(f, y)
        d.loc[cur, "tail"] = apply_tail(x, k, b)
        fits.append(dict(month=str(m), fitted_months=i, k=round(k, 2), b=round(b, 4), layer="fitted"))
    return d, pd.DataFrame(fits)


def decide(cv: pd.DataFrame) -> tuple[list[str], str | None]:
    """cv: one row per variant with mae, surge_mae, surge_dm_p. Returns (passing, winner) under the registered rule."""
    b = cv.loc["base"]
    passing = [v for v in CANDIDATES if v in cv.index
               and cv.loc[v, "surge_mae"] <= b["surge_mae"] - SURGE_GAIN
               and cv.loc[v, "surge_dm_p"] < ALPHA
               and cv.loc[v, "mae"] <= b["mae"] + OVERALL_GUARD]
    return passing, (min(passing, key=lambda v: cv.loc[v, "surge_mae"]) if passing else None)


def score(d: pd.DataFrame) -> pd.DataFrame:
    month = pd.PeriodIndex(d["delivery_day"], freq="M")
    windows = {CV_NAME: month.isin(CV), **{k: month.isin(v) for k, v in REPORT.items()}}
    rows = []
    for win, mask in windows.items():
        g = d[mask]
        if not len(g):
            continue
        for v in ["base"] + CANDIDATES:
            m = surge_metrics(g["actual"], g[v], g["naive"], g["base"], g["delivery_day"])
            rows.append(dict(window=win, variant=v, days=int(g["delivery_day"].nunique()), **m))
    out = pd.DataFrame(rows)
    b = out[out["variant"] == "base"].set_index("window")
    out["delta_mae"] = out["mae"] - out["window"].map(b["mae"])
    out["delta_surge_mae"] = out["surge_mae"] - out["window"].map(b["surge_mae"])
    return out


def load(path: Path, col: str) -> pd.DataFrame:
    p = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    p = p.rename(columns={"naive_d1": "naive"})
    p = p.dropna(subset=["actual", "naive", col]).copy()
    p["delivery_day"] = pd.to_datetime(p["delivery_day"]).dt.date.astype(str)
    p["base"] = p[col]
    return p


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=str(C.REPORTS / "phase1_predictions.csv"))
    ap.add_argument("--col", default="ada4")
    ap.add_argument("--tag", default="", help="suffix for the output files (stage 2)")
    a = ap.parse_args(argv)

    d, fits = walk_forward(load(Path(a.preds), a.col), a.col)
    out = score(d)
    sfx = f"_{a.tag}" if a.tag else ""
    out.round(4).to_csv(C.REPORTS / f"surge_recal{sfx}.csv", index=False)
    fits.to_csv(C.REPORTS / f"surge_recal_fits{sfx}.csv", index=False)

    cv = out[out["window"] == CV_NAME].set_index("variant")
    passing, winner = decide(cv)
    (C.REPORTS / f"surge_recal_choice{sfx}.json").write_text(json.dumps(dict(
        winner=winner, passing=passing,
        stage=("stage 2 (wx_ws, live inputs)" if a.tag else "stage 1 (production ensemble CV predictions)"),
        next_step=("stage 2: same layer on the wx_ws live-scenario CV predictions, same rule" if winner and not a.tag
                   else "add the layer to the daily forecast" if winner else "production unchanged"),
        rule=(f"CV surge-hour MAE at least {SURGE_GAIN} EUR/MWh lower than base, Diebold-Mariano p < {ALPHA} on those hours, "
              f"and overall CV MAE at most {OVERALL_GUARD} EUR/MWh worse; lowest CV surge-hour MAE wins"),
        predictions=f"{Path(a.preds).name}:{a.col}", cv_months=f"{CV[0]}..{CV[-1]}", preregistration=DOC,
        cv={v: dict(mae=round(float(cv.loc[v, "mae"]), 3), surge_mae=round(float(cv.loc[v, "surge_mae"]), 2),
                    surge_bias=round(float(cv.loc[v, "surge_bias"]), 2),
                    surge_dm_p=None if v == "base" else round(float(cv.loc[v, "surge_dm_p"]), 4)) for v in cv.index}),
        indent=2) + "\n")
    print(out.round(3).to_string(index=False))
    print("passing:", passing, "| winner:", winner)


if __name__ == "__main__":
    main()
