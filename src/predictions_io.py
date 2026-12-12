"""Writing the walk-forward back-test, reports/predictions.csv (A7a, docs/research/2026-12-a7-repository-growth.md).

The file is committed to git at every retrain. Written at full float precision (17 significant digits) every version cost
about 4 MB in the repository, even in weeks when no prediction changed. Rounded to the cent it costs 0.05 MB when only a
month is appended, and 1.3 MB when every row changes. A price rounded to the cent moves an MAE by less than 0.005 EUR/MWh.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config as C

PRICE_DECIMALS = 2          # every float column except the probabilities is a price in EUR/MWh
PROB_DECIMALS = 4           # prob_* columns: 0.0001 is far below any threshold the pipeline or the dashboard uses


def rounded(p: pd.DataFrame) -> pd.DataFrame:
    """A copy with prices to the cent and probabilities to 4 decimals; other columns as they are."""
    out = p.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(PROB_DECIMALS if str(c).startswith("prob_") else PRICE_DECIMALS)
    return out


def write(p: pd.DataFrame, path: Path | None = None) -> None:
    """Write the back-test rounded. The frame passed in is not changed."""
    rounded(p).to_csv(path or C.REPORTS / "predictions.csv", index_label="timestamp_utc")   # C.REPORTS at call time (tests move it)
