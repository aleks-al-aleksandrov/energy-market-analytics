"""Model Lab (Data Scientist view): leaderboard, SHAP, calibration, classifier, monitoring."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
import theme as T

T.setup("Model Lab")
top = st.container()
_pb = T.production_backtest()
_head = ""
if "cv" in _pb:
    _cv = _pb["cv"]
    _head = (f"The model in production, an <b>adaptive ensemble of four</b>, misses by <b>€{_cv['mae']:.2f}/MWh</b> on 25 walk-forward months: "
             f"<b>{100 * _cv['skill']:.1f}%</b> less than the naive baseline (95% CI {100 * _cv['lo']:.1f}% to {100 * _cv['hi']:.1f}%)")
    if "holdout" in _pb:
        _ho = _pb["holdout"]
        _head += f". On Aug–Oct 2026 (inspected, shown for information): €{_ho['mae']:.2f}, {100 * _ho['skill']:.1f}% less."
with top:
    T.header("Models", "Model lab",
             "Every model that was tried, including the ones that lost, evaluated on 25 walk-forward months and a final "
             "3-month holdout, with Diebold-Mariano significance against the best naive baseline.",
             ["Optuna · 50 trials", "MLflow tracked", "SHAP", "Quantile LightGBM", "PSI drift"], headline=_head)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Leaderboard", "Explainability", "Probabilistic", "Spike classifier", "Monitoring", "History"])

# ================================================================== leaderboard
from model_lab import explainability, history, leaderboard, monitoring, probabilistic, spike  # noqa: E402

with tab1:
    leaderboard.render()
with tab2:
    explainability.render()
with tab3:
    probabilistic.render()
with tab4:
    spike.render()
with tab5:
    monitoring.render()
with tab6:
    history.render()
