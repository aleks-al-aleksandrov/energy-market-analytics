"""About / Method."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
import theme as T
from i18n import tr

T.setup("About")
T.header("About", "Method, data and limitations",
         "How the numbers on every page are produced, what the models are allowed to know, and where they should not be trusted.")

steps = [("01", "Ingest", "ENTSO-E prices, load, wind/solar forecasts, generation, flows · Open-Meteo weather · monthly Parquet cache"),
         ("02", "Clean", "UTC index · 15-min → hourly mean · gaps ≤ 3 h interpolated · negative prices kept & flagged"),
         ("03", "Features", "Only what is known at 12:00 CET on D-1: price lags, neighbours D-1, ENTSO-E forecasts, D-1 weather, calendar"),
         ("04", "Models", "Naive ×2 · Ridge · LightGBM (Optuna) · LEAR · MLP · adaptive ensemble · quantiles · spike classifier"),
         ("05", "Evaluate", "Expanding-window walk-forward · 3-month final holdout · MAE, skill, Diebold-Mariano"),
         ("06", "Value", "Battery LP settled at actual prices · SHAP · drift monitoring · next-day forecast")]
st.markdown("<div class='flow'>" + "<span class='arrow' aria-hidden='true'>→</span>".join(
    f"<div class='step'><div class='n'>{n}</div><div class='t'>{tr(t)}</div><div class='d'>{tr(d)}</div></div>" for n, t, d in steps)
    + "</div>", unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1:
    st.markdown("""<div class='info-card'><h3>Data</h3><ul>
<li><b>ENTSO-E Transparency Platform</b> (entsoe-py): day-ahead prices BG/RO/GR/HU, actual load, day-ahead load forecast,
day-ahead wind/solar forecast, actual generation per type, physical flows BG ↔ RO, GR, RS, MK, TR.</li>
<li><b>Open-Meteo</b>: observed weather (Historical Weather API) and forecasts issued the day before (Previous Runs API, D-1 run)
for Sofia (demand), Dobrich (wind) and Stara Zagora (solar).</li>
<li><b>Calendar</b>: Bulgarian public holidays and bridge days (<code>holidays</code>).</li></ul></div>
<div class='info-card'><h3>Cleaning</h3><ul>
<li>Everything is stored in <b>UTC</b>; 23/25-hour DST days need no special case. Display is Europe/Sofia.</li>
<li>15-minute data (BG day-ahead since October 2025) is <b>averaged to hourly</b>.</li>
<li>Gaps ≤ 3 h are linearly interpolated; longer gaps stay missing and those hours are dropped from training.</li>
<li>Negative and extreme prices are <b>kept</b> and flagged — they are real.</li></ul></div>""", unsafe_allow_html=True)
with c2:
    st.markdown("""<div class='info-card'><h3>Forecasting</h3><ul>
<li>Target: hourly BG day-ahead price for delivery day D, forecast at gate closure (12:00 CET on D-1).</li>
<li><b>Expanding-window walk-forward</b> over 25 months, then a final 3-month holdout. Every change is adopted only by a rule
fixed in advance on the walk-forward months. The holdout has been inspected while improving the models, so the
<b>live track record</b> (forecasts logged before the auction since November 2026) is now the clean test.</li>
<li>In production: an <b>adaptive ensemble</b> of LightGBM, Ridge, a level-adjusted LightGBM and LEAR, retrained weekly, plus a
15-minute shape model.</li>
<li>Metrics: MAE, RMSE, skill vs best naive, Diebold-Mariano, pinball loss and coverage, PR-AUC with a cost-based threshold.</li></ul></div>
<div class='info-card'><h3>Limitations</h3><ul>
<li>Hydro reservoir levels, regional price stress and the generation mix were tested in December 2026 and did not pass the rule. Interconnector capacities, REMIT outages, and fuel and carbon prices (monthly gas, daily TTF, Brent,
a carbon proxy) were tested and did not improve the forecast (capacity and fuels failed the pre-set CV-only adoption rule, so they are not used). Daily TTF history is only 16 months deep.</li>
<li>ENTSO-E's day-ahead wind/solar forecast for Bulgaria comes after gate closure (missing on every live run). Until December 2026
the back-test assumed it, which made it €3.42/MWh optimistic. Production now estimates wind/solar from the D-1 weather forecast,
adopted by a pre-registered CV rule (CV MAE €21.41 with live inputs, against €24.76 before). It still needs ENTSO-E's load
forecast, out by about 08:50 UTC (without it the error is €2.56 larger), so the run starts after that.</li>
<li>The adaptive band holds 80 % of prices on the walk-forward months and widens itself after misses; the earlier fixed band held only 75 % in the autumn-2026 surge.</li>
<li>Battery: day-ahead only, price-taker, no network fees or intraday revenue; degradation is a configurable cost and reserve capacity is indicative only.</li>
<li><b>Design and accessibility:</b> chart colours are a validated colour-blind-safe palette with a fixed order, every chart has a table view and CSV download, text meets WCAG AA contrast, and charts carry screen-reader descriptions.</li></ul></div>""",
                unsafe_allow_html=True)
st.markdown("<div class='muted'>The dashboard reads only precomputed files in <code>reports/</code> and never calls the ENTSO-E API. "
            "Rebuild everything with <code>python -m src.run_all --plus</code>.</div>", unsafe_allow_html=True)

# --- re-tests of rejected inputs ---------------------------------------------------------------------------------------------
_rt, _fc = T.load_json("retest_status.json"), T.load_json("feature_choice.json")
if _rt:
    T.section("Re-tests of rejected inputs", "Checked again every week by src/retest_optional.py; the standing CV-only adoption rule decides, never the holdout")
    _pr = _rt.get("revision_probe", {})
    if _rt.get("outages_testable"):
        T.takeaway("Outage history can now be tested leak-free (the API returns several revisions per document, or enough point-in-time snapshots exist). "
                   "The outage experiment was re-run on CV months; see the Model Lab for the outcome.", "action")
    else:
        T.takeaway(f"Outages cannot be tested yet: the ENTSO-E API still returns one revision per document ({_pr.get('documents_with_multiple_revisions', 0)} of "
                   f"{_pr.get('documents', 0)} have several) and only {_rt.get('pit_days', 0)} of {_rt.get('pit_days_needed', 0)} point-in-time snapshot days have been collected. "
                   "The daily forecast workflow keeps collecting them.", "warning")
    if _fc:
        T.takeaway(f"Interconnector capacity and fuel prices were re-tested on the current data: CV MAE €{_fc.get('cv_mae_with_capacity', float('nan')):.2f} with capacity and "
                   f"€{_fc.get('cv_mae_with_fuels', float('nan')):.2f} with fuels, against €{_fc.get('cv_mae_base', float('nan')):.2f} without either, so neither is adopted.", "insight")

T.next_steps([("overview.py", "Market overview", "Start with the prices."),
              ("views/0_Trader_Brief.py", "Trader brief", "Tomorrow's forecast in plain language."),
              ("views/5_Model_Lab.py", "Model lab", "Every model that was tried.")])
