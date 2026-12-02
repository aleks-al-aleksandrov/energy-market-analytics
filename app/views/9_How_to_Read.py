"""How to read this: every number on the dashboard explained in plain language, using tomorrow's real forecast as the example."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

import theme as T
from i18n import tr

T.setup("How to read this")
fc, trk, mc = T.load_csv("forecast_next_day.csv"), T.load_csv("live_track_record.csv"), T.load_json("mc_summary.json")

hl = ""
if fc is not None and len(fc):
    f = fc.assign(t=pd.to_datetime(fc["time_local"]))
    avg, lo, hi = f["forecast_eur_mwh"].mean(), f["p10_eur_mwh"].mean(), f["p90_eur_mwh"].mean()
    f = f.sort_values("t").reset_index(drop=True)
    _start = int(f["forecast_eur_mwh"].rolling(3).mean().idxmin()) - 2            # cheapest run of three consecutive hours
    cheap = f.iloc[_start:_start + 3]
    dear = f.loc[f["forecast_eur_mwh"].idxmax()]
    day = pd.Timestamp(f["delivery_day"].iloc[0])
    hl = (f"For {day:%A %d %B} the model expects an average of <b>€{avg:.0f}/MWh</b>. The cheapest hours are around "
          f"<b>{cheap['t'].iloc[0]:%H:%M}</b> and the most expensive is <b>{dear['t']:%H:%M}</b> (about €{dear['forecast_eur_mwh']:.0f}).")
T.header("Guide", "How to read this dashboard",
         "No statistics needed. Each number below is explained with tomorrow's real forecast as the example, together with how far to trust it.",
         ["Plain language", "Tomorrow as the example", "What the model cannot see"], headline=hl)

T.toc([("tomorrow", "Tomorrow's numbers"), ("trust", "How far to trust it"), ("money", "Numbers in euros"), ("blind", "What it cannot see"),
       ("words", "Words used")])


def explain(col, title: str, value: str, meaning: str, example: str = "") -> None:
    col.markdown(f"<div class='info-card'><h3>{tr(title)}</h3><div style='font-size:1.7rem;font-weight:700;line-height:1.2;margin:2px 0 8px;font-variant-numeric:tabular-nums'>{value}</div>"
                 f"<p>{tr(meaning)}</p>" + (f"<p class='side-hint'>{tr(example)}</p>" if example else "") + "</div>", unsafe_allow_html=True)


# --- tomorrow --------------------------------------------------------------------------------------------------------------------
T.section("Tomorrow's numbers", anchor="tomorrow", subtitle="What the forecast says, and what each number means")
if fc is not None and len(fc):
    c1, c2, c3 = st.columns(3)
    explain(c1, "The forecast", f"€{avg:.0f}",
            "The most likely price, averaged over the 24 hours of tomorrow, in euros per megawatt-hour (MWh). A household uses about 0.3 MWh a month.",
            "The line on every forecast chart is this number, hour by hour.")
    explain(c2, "The range (band)", f"€{lo:.0f}–{hi:.0f}",
            "The price should land inside this range in about 8 hours out of 10. A wide range means the model is less sure, not that it is broken.",
            "Shown as the shaded area around the forecast line. The figure is the average of the hourly ranges.")
    sp = float(f["spike_probability"].max()) if "spike_probability" in f else float("nan")
    explain(c3, "Spike risk", f"{100 * sp:.0f}%" if pd.notna(sp) else "—",
            "The chance that some hour jumps far above yesterday's level. Below 10 % is calm; above 30 % means keep an eye on the evening peak.",
            "This is the highest hourly chance for tomorrow.")
    T.takeaway(f"<b>In practice:</b> use power or charge a battery around {cheap['t'].iloc[0]:%H:%M}–{cheap['t'].iloc[-1] + pd.Timedelta(hours=1):%H:%M}; "
               f"avoid {dear['t']:%H:%M}. The difference is about €{dear['forecast_eur_mwh'] - cheap['forecast_eur_mwh'].mean():.0f}/MWh.", "action")
else:
    T.missing("Next-day forecast")

# --- trust -------------------------------------------------------------------------------------------------------------------------
T.section("How far to trust it", anchor="trust", subtitle="Two honest tests: two years of history, and every forecast made live since November 2026")
c1, c2 = st.columns(2)
explain(c1, "The history test", "25 months",
        "The model was tested month by month, each time trained only on the past, and compared with the simplest rule: tomorrow = today. "
        "It beat that rule clearly, and a statistical test (Diebold-Mariano) confirms the difference is not luck.")
if trk is not None and len(trk):
    w = trk["hours"]
    mm, mn = (trk["mae_model"] * w).sum() / w.sum(), (trk["mae_naive"] * w).sum() / w.sum()
    won = int((trk["mae_model"] < trk["mae_naive"]).sum())
    explain(c2, "The live record", f"{len(trk)} days",
            f"Every forecast is saved before the auction and scored afterwards. Nobody can edit it. So far the average miss is €{mm:.0f}/MWh "
            f"against €{mn:.0f} for 'same as yesterday', and the model was closer on {won} of {len(trk)} days.",
            "A few weeks prove little either way: read the number together with the day count.")
else:
    explain(c2, "The live record", "—", "Every forecast is saved before the auction and scored when the real prices come out.")
T.takeaway("<b>Rule of thumb:</b> treat the forecast as a well-informed starting point, check the range before acting, and be most careful on "
           "days with a wide range or a high spike risk.", "insight")

# --- money -------------------------------------------------------------------------------------------------------------------------
T.section("Numbers in euros", anchor="money", subtitle="How the battery and risk pages turn the forecast into money")
c1, c2 = st.columns(2)
explain(c1, "€ per MW-year", "≈ €100k",
        "What a 1 MW / 2 MWh battery would have earned in a year by charging in cheap hours and selling in expensive ones, following the forecast. "
        "It is compared with perfect knowledge of the future (the ceiling) and with the simple 'same as yesterday' rule.")
if mc is not None:
    a = mc["annual"]
    explain(c2, "The risk range", f"€{a['p05'] / 1000:.0f}k–{a['p95'] / 1000:.0f}k",
            "Thousands of simulated years built from the forecast's real past mistakes. In 9 years out of 10 the battery's revenue lands in this range. "
            "It is deliberately cautious.")
else:
    explain(c2, "The risk range", "—", "Thousands of simulated years built from the forecast's real past mistakes.")

# --- blind spots -------------------------------------------------------------------------------------------------------------------
T.section("What the model cannot see", anchor="blind", subtitle="Where to rely on your own judgement")
st.markdown("<div class='info-card'><ul>"
            f"<li>{tr('<b>Sudden shocks</b>: a plant trip, a line outage or a political decision after the forecast was made.')}</li>"
            f"<li>{tr('<b>New price regimes</b>: when prices move to a level never seen before, it adapts with a delay of days to weeks.')}</li>"
            f"<li>{tr('<b>Hydro reservoirs and planned outages</b>: not in the data yet.')}</li>"
            f"<li>{tr('<b>Your own trades</b>: it assumes you are too small to move the price.')}</li>"
            "</ul></div>", unsafe_allow_html=True)

# --- glossary ----------------------------------------------------------------------------------------------------------------------
T.section("Words used", anchor="words")
gl = pd.DataFrame({"Meaning": [
    "The auction held every day at noon that sets the price of each hour (and each 15 minutes) of the next day.",
    "Euros per megawatt-hour, the unit every price on this site uses.",
    "Mean absolute error: the average size of a miss, in €/MWh. Lower is better.",
    "The forecast's advantage over the simple rule 'tomorrow = today'.",
    "An hour where the price jumps far above yesterday's level.",
    "Four different models combined; the one that has been most accurate in the last two weeks gets the most weight.",
]}, index=[tr(x) for x in ["Day-ahead market", "€/MWh", "MAE", "Skill vs naive", "Spike", "Ensemble"]])
gl["Meaning"] = gl["Meaning"].map(tr)
gl.index.name = tr("Word")
T.table(gl)

T.next_steps([("overview.py", "Ask the market", "Pick a question; the answer is computed from tomorrow's forecast."),
              ("views/0_Trader_Brief.py", "Trader brief", "Tomorrow's forecast turned into actions."),
              ("views/3_Forecast.py", "Forecast", "The full forecast, the history test and the live record.")])
