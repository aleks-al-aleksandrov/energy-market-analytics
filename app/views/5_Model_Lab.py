"""Model Lab (Data Scientist view): leaderboard, SHAP, calibration, classifier, monitoring."""
from __future__ import annotations

import importlib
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

from i18n import tr  # noqa: E402
from i18n_bg import BG  # noqa: E402
from model_lab import KEY, TABS  # noqa: E402

# Lazy tabs: only the open tab runs. Before, every visit ran all six: 21 charts, 14 of them in tabs nobody had opened.
_shown = [tr(t) for t in TABS]
if st.session_state.get(KEY) not in (None, *_shown):
    # a label in the other language (the language was switched, or a test named the tab in English): keep the same tab
    _was = next((t for t in TABS if st.session_state[KEY] in (t, BG.get(t))), None)
    st.session_state[KEY] = tr(_was) if _was else _shown[0]

for _tab, _module in zip(st.tabs(list(TABS), key=KEY, on_change="rerun"), TABS.values()):
    if _tab.open:
        with _tab:
            importlib.import_module(f"model_lab.{_module}").render()

# the page's foot, below every tab (it sat in history.py at module level, so it ran once per server process)
T.next_steps([("views/3_Forecast.py", "Forecast", "The chosen model in the back-test and live."),
              ("views/6_Battery.py", "Battery simulation", "What forecast skill is worth in money."),
              ("views/7_About.py", "About and method", "Data, cleaning and limitations.")])
