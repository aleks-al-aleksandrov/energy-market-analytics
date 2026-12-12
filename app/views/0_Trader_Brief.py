"""Trader brief: tomorrow's forecast turned into actions, with how much to trust it. Every number comes from reports/."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import theme as T
from i18n import tr

from src import battery as B
from src import config as C

T.setup("Trader Brief")
nd = T.load_csv("forecast_next_day.csv")
T.model_notice(nd)
m = T.load_market()
if nd is None or m is None or not len(nd):
    T.header("Decide", "Trader brief")
    T.missing("Next-day forecast (python -m src.predict_next_day)")
    st.stop()

day = pd.Timestamp(nd["delivery_day"].iloc[0])
f = nd["forecast_eur_mwh"].to_numpy()
hrs = T.hour_labels(nd["time_local"])                # delivery periods in Sofia time: "17–18"
base = float(np.mean(f))
p10, p90 = nd["p10_eur_mwh"].to_numpy(), nd["p90_eur_mwh"].to_numpy()
band_rel = float(np.mean(p90 - p10) / base)
price = m["price_BG"].dropna()
last7, last30, last365 = price.tail(24 * 7).mean(), price.tail(24 * 30).mean(), price.tail(24 * 365).mean()
spike = nd["spike_probability"].to_numpy()

_d7 = base / last7 - 1
_vs7 = "in line with" if abs(_d7) < 0.01 else f"{abs(100 * _d7):.0f}% {'above' if _d7 > 0 else 'below'}"
T.header("Decide", f"Trader brief · delivery {day:%A %d %B %Y}",
         "What the forecast means for tomorrow, what to do about it, and how far to trust it. Rule-based and computed from the project's own "
         "forecasts and back-tests — a decision aid, not trading advice.",
         [f"Model trained until {nd['model_trained_until'].iloc[0]}", f"Generated {nd['generated_at'].iloc[0]} Sofia time", "Gate closure 12:00 CET (13:00 Sofia time) on D-1"],
         headline=(f"Expected base price <b>€{base:.0f}/MWh</b> ({_vs7} the last 7 days), cheapest at <b>{hrs[int(f.argmin())]}</b> "
                   f"(€{f.min():.0f}) and dearest at <b>{hrs[int(f.argmax())]}</b> (€{f.max():.0f}). Highest spike probability: {100 * spike.max():.0f}% at {hrs[int(spike.argmax())]}."))

T.confidence_banner()                                            # one line when the live check says watch / re-test
T.toc([("what-to-do", "What to do"), ("trust", "How much to trust it"), ("playbook", "Playbook")])
T.data_gap_notice(nd)

# --- headline numbers -------------------------------------------------------------------------------------
k = st.columns(5)
T.kpi(k[0], "Expected base price", T.fmt_eur(base, 0), "24h average, EUR/MWh", accent=True, spark=f,
      delta=T.delta_chip(100 * (base / last7 - 1), "% vs last 7 days", digits=0))
peak = f[7:19].mean() if len(f) >= 19 else f.mean()
T.kpi(k[1], "Peak block 08–20", T.fmt_eur(peak, 0), f"{(peak - base) / base * 100:+.0f}% vs base")
T.kpi(k[2], "Daily spread", T.fmt_eur(f.max() - f.min(), 0), f"{hrs[int(f.argmin())]} low → {hrs[int(f.argmax())]} high")
T.kpi(k[3], "Uncertainty", f"±{band_rel * 50:.0f}%", f"10–90 % band is {np.mean(p90 - p10):.0f} EUR wide")
level = C.spike_risk_level(spike.max())
T.kpi(k[4], "Spike risk", f"{100 * spike.max():.0f}%", f"<span style='color:{T.RISK[level]}' aria-hidden='true'>●</span> {level} · peak hour {hrs[int(spike.argmax())]}")
T.trust_strip()                                                  # how far to trust it, before the chart

# --- chart ------------------------------------------------------------------------------------------------------
net = B.schedule_day(f, B.Battery())
with T.card(f"Tomorrow: a €{f.max() - f.min():.0f} intraday spread, {'enough' if net.any() else 'not enough'} to cycle a battery",
            "Forecast with 10–90 % band · shaded bars = where a 1 MW / 2 MWh battery would charge (blue) and discharge (red)",
            T.legend_html([("Forecast", T.ACCENT), ("10–90 % band", T.rgba(T.ACCENT, .4)), ("Charge", T.DOWN), ("Discharge", T.UP)])):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hrs, y=p90, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hrs, y=p10, fill="tonexty", fillcolor=T.rgba(T.ACCENT, .16), line=dict(width=0), name="band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hrs, y=f, name="forecast", line=dict(color=T.ACCENT, width=2.8),
                             hovertemplate="%{x} · <b>%{y:.0f}</b> EUR/MWh<extra></extra>"))
    for i, v in enumerate(net):
        if abs(v) > 1e-6:
            fig.add_vrect(x0=i - 0.5, x1=i + 0.5, fillcolor=T.rgba(T.UP if v > 0 else T.DOWN, .14), line_width=0, layer="below")
    fig.update_xaxes(title="hour (Sofia time)", type="category", dtick=2)
    fig.update_yaxes(title="EUR/MWh")
    T.chart(fig, 380, legend=False)


# 24-hour risk strip: spike probability per hour, coloured by the same thresholds as the KPI
with T.card("Spike risk by hour", "Probability that the price exceeds recent level + the training-P95 excess · thresholds: 10 % medium, 30 % high",
            T.legend_html([("Low", T.RISK["low"]), ("Medium", T.RISK["medium"]), ("High", T.RISK["high"])], "box")):
    lvl_of = C.spike_risk_level
    fig = go.Figure(go.Bar(x=hrs, y=100 * spike, marker=dict(color=[T.RISK[lvl_of(v)] for v in spike], cornerradius=3),
                           customdata=[lvl_of(v) for v in spike],
                           hovertemplate="%{x} · <b>%{y:.1f}%</b> (%{customdata})<extra></extra>"))
    fig.add_hline(y=100 * C.SPIKE_RISK_MEDIUM, line=dict(color=T.MUTED, width=1, dash="dot"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="hour (Sofia time)", type="category", dtick=2, showspikes=False)
    fig.update_yaxes(title="spike probability (%)", rangemode="tozero")
    T.chart(fig, 220, legend=False)

# --- the playbook: rule-based actions -------------------------------------------------------------------------
T.section("What to do", anchor="what-to-do", subtitle="Rule-based reading of tomorrow's forecast")
charge = [hrs[i] for i, v in enumerate(net) if v < -1e-6]
sell = [hrs[i] for i, v in enumerate(net) if v > 1e-6]
rev = float(np.sum(net * f))
_mc = (T.load_json('mc_summary.json') or {}).get('next_day')
_mc = _mc if _mc and _mc.get('delivery_day') == str(day.date()) else None
actions = []
if charge and sell:
    actions.append(("Battery", f"Charge {', '.join(charge)}; discharge {', '.join(sell)}.",
                    f"Expected €{rev:,.0f} per MW at forecast prices (1 MW / 2 MWh, 90 % efficiency, one cycle)."
                    + (f" Monte Carlo range (P10–P90): {'−' if _mc['p10'] < 0 else ''}€{abs(_mc['p10']):,.0f} to €{_mc['p90']:,.0f}, median €{_mc['p50']:,.0f}: realised revenue usually falls below the "
                       "forecast-price figure because the schedule sells where the forecast is too high." if _mc else "")))
else:
    actions.append(("Battery", "No profitable cycle at forecast prices.", "The forecast spread does not cover the round-trip losses."))
gap = 100 * (base / last30 - 1)
if gap > 15:
    actions.append(("Price regime", f"Tomorrow's forecast is {abs(gap):.0f}% above the 30-day average (€{last30:.0f}): treat it as a high-price regime.",
                    "Tree models under-forecast when prices exceed what they were trained on; lean towards the upper half of the band."))
elif gap < -15:
    actions.append(("Price regime", f"Tomorrow's forecast is {abs(gap):.0f}% below the 30-day average (€{last30:.0f}).",
                    "Check for a one-off driver (holiday, very high solar) before assuming a lasting move."))
else:
    actions.append(("Price regime", f"Forecast is within {abs(gap):.0f}% of the 30-day average (€{last30:.0f}).", "No regime-shift warning."))
if "forecast_level_eur_mwh" in nd:
    lvl = float(nd["forecast_level_eur_mwh"].mean())
    blend = float(nd["forecast_blend_eur_mwh"].mean())
    gap_m = 100 * (lvl / base - 1)
    if abs(gap_m) > 10:
        actions.append(("Model disagreement", f"The level-adjusted cross-check says €{lvl:.0f} against €{base:.0f} ({'−' if gap_m < 0 else '+'}{abs(gap_m):.0f}%); a 50/50 blend gives €{blend:.0f}.",
                        "The two models disagree by more than 10 %: the price level is moving. The cross-check did better in the October-2026 surge but worse in most "
                        "earlier level shifts, so treat the blend as a hedge, not as a better forecast."))
    else:
        actions.append(("Model agreement", f"Level-adjusted cross-check (€{lvl:.0f}) is within {abs(gap_m):.0f}% of the main forecast.", "No sign of a regime problem."))
if band_rel > 0.25:
    actions.append(("Hedging", f"Wide band (±{band_rel * 50:.0f}% of the price).", "Do not rely on the point forecast; hedge more of the open position or cut size."))
else:
    actions.append(("Hedging", f"Band is moderate (±{band_rel * 50:.0f}%).", "The point forecast is usable for sizing; keep normal risk limits."))
# ranges and the top three instead of a list of single hours (J15)
hot = [i for i in range(len(spike)) if spike[i] >= C.SPIKE_RISK_MEDIUM]
top3 = sorted(hot, key=lambda i: -spike[i])[:3]
_hot_txt = (f"highest {', '.join(f'{hrs[i]} ({100 * spike[i]:.0f}%)' for i in top3)}; 10% or more in {T.hour_runs([int(hrs[i][:2]) for i in hot])}"
            if hot else "no hour reaches 10%")
actions.append(("Spike watch", f"Spike probability: {_hot_txt}.",
                f"Spike = price more than the P95 excess ({nd['spike_definition'].iloc[0] if 'spike_definition' in nd else 'recent level + excess'})."))
lowest = int(f.argmin())
actions.append(("Cheapest hour", f"Cheapest forecast hour is {hrs[lowest]} at €{f[lowest]:.0f}.",
                "Near-zero hours (< €5) happen on sunny weekends and holidays at midday; avoid selling into them and consider charging."))
for title, headline, why in actions:
    # translate each part on its own (the composed block would only match a wrapper key and stay English)
    st.markdown(f"<div class='takeaway action' role='note'><span class='ti' aria-hidden='true'>→</span><div><b>{tr(title)}.</b> {tr(headline)}<br><span style='color:var(--muted)'>{tr(why)}</span></div></div>",
                unsafe_allow_html=True)

# --- context: gas, coupling ---------------------------------------------------------------------------------------
s_ttf = T.load_ttf()
cols = st.columns(3)
if s_ttf is not None:
    _ref = s_ttf[s_ttf.index <= s_ttf.index[-1] - pd.Timedelta(days=30)]
    _ch = f"{100 * (s_ttf.iloc[-1] / _ref.iloc[-1] - 1):+.0f}% in 30 days · ".replace("-", "−") if len(_ref) else ""
    T.kpi(cols[0], "TTF gas", f"€{s_ttf.iloc[-1]:.0f}", f"/MWh · {_ch}{s_ttf.index[-1]:%d %b}", spark=s_ttf.tail(90), spark_color=T.RED)
if "price_RO" in m:
    sp = (m["price_BG"] - m["price_RO"]).dropna()
    c30, c365 = (sp.tail(24 * 30).abs() < T.COUPLED_TOL).mean() * 100, (sp.tail(24 * 365).abs() < T.COUPLED_TOL).mean() * 100
    T.kpi(cols[1], "Coupling with Romania", f"{c30:.0f}%", f"hours within €1 · 12-month {c365:.0f}%",
          delta=T.delta_chip(c30 - c365, " pp", digits=0))      # a market move: neutral, not good or bad
T.kpi(cols[2], "BG price level", f"€{last7:.0f}", f"7-day average · 30-day €{last30:.0f} · 12-month €{last365:.0f}")

# --- how much to trust it ---------------------------------------------------------------------------------------------
T.section("How much to trust it", anchor="trust", subtitle="The model in production, scored on its own live forecasts (made before gate closure)")
live, bt = T.live_record(), T.production_backtest()
if live:
    k = st.columns(4)
    T.kpi(k[0], "Live MAE", T.fmt_eur(live["mae"]), f"naive €{live['mae_naive']:.1f} · {live['days']} days",
          delta=T.delta_chip(100 * (live["mae"] - live["mae_naive"]) / live["mae_naive"], "% vs naive", good_when_up=False), accent=True)
    T.kpi(k[1], "Average bias", f"{live['bias']:+.1f}".replace("-", "−"), "actual − forecast · positive = forecast too low")
    T.kpi(k[2], "Band coverage", f"{100 * live['coverage']:.0f}%", "target 80 %")
    T.kpi(k[3], "Back-test skill", f"{100 * bt['cv']['skill']:.0f}%" if "cv" in bt else "—", "vs naive, 25 test months")
    _note = T.excluded_note(live)
    _rec = live["frame"].tail(7)
    _b7 = float((_rec["bias"] * _rec["hours"]).sum() / _rec["hours"].sum()) if len(_rec) else 0.0
    if abs(_b7) > 10:
        T.takeaway(f"Over the last {len(_rec)} live days the forecast was <b>€{abs(_b7):.0f}/MWh too {'low' if _b7 > 0 else 'high'}</b> on average. "
                   f"The model follows a moving price level with a delay, so lean {'up' if _b7 > 0 else 'down'} from the point forecast.", "warning")
    if _note:
        st.caption(_note)
T.takeaway("<b>Known blind spots:</b> plant outages (Kozloduy nuclear, lignite units), reservoir levels, sudden gas moves inside the day, and "
           "any interconnector constraint announced after the forecast was made. None of these are in the model — check them manually before acting.", "warning")

# --- general playbook (what the project found) -------------------------------------------------------------------------
T.section("Playbook for common situations", anchor="playbook", subtitle="What the 2023–2026 data say, and what a trader or analyst can do about it")
# computed, not asserted: which hours rose most between the same 61 days one year ago and now
now_w = price.index.max()
cur = price[price.index > now_w - pd.Timedelta(days=61)]
prev = price[(price.index > now_w - pd.Timedelta(days=61 + 365)) & (price.index <= now_w - pd.Timedelta(days=365))]
hr = (cur.groupby(cur.index.hour).mean() - prev.groupby(prev.index.hour).mean()).dropna()
gas_row = ("Gas price spike", f"Over the last 61 days vs a year ago prices rose by about €{hr.loc[0:5].mean():.0f} at night, "
           f"€{hr.loc[17:22].mean():.0f} in the evening and €{hr.loc[10:15].mean():.0f} at midday",
           "Baseload (night) exposure moved most: hedge that first; expect an upward forecast bias and lean to the upper band")
rows = [
    gas_row,
    ("Sunny weekend or holiday", "Midday prices fall towards zero or below (negative hours peak at 14:00, most often in spring)", "Charge a battery at midday, avoid selling into the trough, sell in the evening"),
    ("Low Romanian import capacity", "BG decouples from Romania: the average price gap was about twice as large when import capacity was in its lowest 20 %", "Treat BG as a local market that day; widen risk limits"),
    ("High wind forecast in the north-east", "Lower residual load (the wind forecast is among the top price drivers)", "Wind forecast misses mostly hit intraday and imbalance prices, not the day-ahead price"),
    ("Price level far above recent history", "Tree models stop extrapolating and under-forecast", "Use the level-adjusted forecast as a cross-check (it did best in Oct 2026)"),
]
T.table(pd.DataFrame(rows, columns=["Situation", "What happens", "What to do"]).set_index("Situation"))

T.next_steps([("views/3_Forecast.py", "Forecast detail", "Back-test, error heatmap and the live track record."),
              ("views/6_Battery.py", "Battery simulation", "What the schedule earns and the Monte Carlo revenue range."),
              ("views/5_Model_Lab.py", "Model lab", "Every model that was tried, with significance tests.")])
