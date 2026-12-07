"""Band recentring study (docs/experiments/2026-12-band-recentre.md): synthetic data only."""
import numpy as np
import pandas as pd

from src.experiments import band_recentre_experiment as B


def _frame():
    return pd.DataFrame({"ens": [400.0, 100.0], "q10": [200.0, 80.0], "q50": [250.0, 100.0], "q90": [300.0, 130.0],
                         "lgbm": [260.0, 90.0]})


def test_shift_moves_the_band_and_keeps_its_width():
    d = _frame()
    lo, hi = B.shifted(d, "lgbm")
    assert list(lo) == [340.0, 90.0] and list(hi) == [440.0, 140.0]
    assert np.allclose(hi - lo, d["q90"] - d["q10"])
    lo0, hi0 = B.shifted(d, None)
    assert list(lo0) == [200.0, 80.0] and list(hi0) == [300.0, 130.0]


def test_choose_needs_coverage_worst_window_and_width():
    t = pd.DataFrame([
        dict(variant="production", split="cv", coverage=0.80, worst_30d=0.60, width=100.0),
        dict(variant="shift_lgbm", split="cv", coverage=0.805, worst_30d=0.62, width=104.0),
        dict(variant="shift_q50", split="cv", coverage=0.80, worst_30d=0.65, width=110.0),     # too wide
    ])
    assert B.choose(t) == ("shift_lgbm", ["shift_lgbm"])
