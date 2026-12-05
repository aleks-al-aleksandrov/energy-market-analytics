"""Surge label, blend and scoring shared by production (shadow forecasts) and the surge studies.

Moved out of src/experiments/surge_training_experiment.py (ADR-0003 #1) so the daily path never imports a study.
The rule constants are the ones registered in ADR-0002 and docs/experiments/2026-12-surge-training.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SURGE_Q = 0.95            # surge = the top 5 % (of hours for scoring; of the excess over the D-1 mean for the label)
SURGE_GAIN = 2.0          # ADR-0002 surge rule: surge-hour MAE at least EUR 2/MWh lower ...
ALPHA = 0.05              # ... with Diebold-Mariano p < 0.05 on those hours ...
OVERALL_GUARD = 0.10      # ... and overall MAE at most EUR 0.10/MWh worse


def surge_label(y: pd.Series, level: pd.Series, train: pd.Series) -> tuple[pd.Series, float]:
    """Production spike definition (ml_plus.fit_spike_model): price minus the D-1 daily mean above the training P95 excess.
    The threshold uses training rows only."""
    dev = y - level
    ok = train & dev.notna()
    thr = float(dev[ok].quantile(SURGE_Q))
    return (dev > thr) & dev.notna(), thr


def blend(base: np.ndarray, surge: np.ndarray, p: np.ndarray) -> np.ndarray:
    """base + p * (surge - base), with p clipped to [0, 1]."""
    return base + np.clip(p, 0.0, 1.0) * (surge - base)


def surge_metrics(actual: pd.Series, pred: pd.Series, naive: pd.Series, ref: pd.Series, day: pd.Series) -> dict:
    """Overall and surge-hour errors of `pred`, and the surge-hour DM test against `ref`."""
    from src.evaluate import diebold_mariano
    a = actual.to_numpy(float)
    surge = a >= np.quantile(a, SURGE_Q)
    e, er, en = (actual - pred), (actual - ref), (actual - naive)
    out = dict(hours=int(len(a)), surge_hours=int(surge.sum()), surge_threshold=float(np.quantile(a, SURGE_Q)),
               mae=float(e.abs().mean()), bias=float((pred - actual).mean()), skill=float(1 - e.abs().mean() / en.abs().mean()),
               surge_mae=float(e[surge].abs().mean()), surge_bias=float((pred - actual)[surge].mean()),
               surge_skill=float(1 - e[surge].abs().mean() / en[surge].abs().mean()))
    if pred.equals(ref):
        out.update(surge_dm_stat=np.nan, surge_dm_p=np.nan)
    else:
        out["surge_dm_stat"], out["surge_dm_p"] = diebold_mariano(e[surge], er[surge], day[surge])
    return out
