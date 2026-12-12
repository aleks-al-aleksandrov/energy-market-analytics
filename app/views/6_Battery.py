"""Battery arbitrage simulation: configurable battery, value ladder, single-day dispatch, sensitivity."""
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
from plotly.subplots import make_subplots

from src import battery as B
from src import live_battery as LB

T.setup("Battery Simulation")
top = st.container()
p = T.load_predictions()
if p is None:
    with top:
        T.header("Value", "What is flexibility worth?", "A battery buys in cheap hours and sells in expensive ones.")
    T.missing("Back-test predictions")
    st.stop()

# J19: the five settings form one change, applied with one button, so moving a slider never starts a 30-second solve on its own
with T.controls("Battery configuration"), st.form("battery_config", border=False):
    c1, c2, c3, c4, c5 = st.columns(5)
    power = c1.slider("Power (MW)", 0.5, 10.0, 1.0, 0.5)
    dur = c2.select_slider("Duration (hours)", [1, 2, 3, 4], value=2)
    eff = c3.slider("Round-trip efficiency", 0.70, 0.98, 0.90, 0.01, format="%.2f")
    deg = c4.slider("Degradation (EUR/MWh)", 0.0, 20.0, 0.0, 1.0,
                    help="Wear cost charged on every MWh cycled; the schedule is optimised net of it.")
    fee = c5.slider("Grid fee (EUR/MWh charged)", 0.0, 30.0, 0.0, 1.0,
                    help="Network tariff paid on every MWh drawn from the grid. Storage tariffs in Bulgaria depend on the connection "
                         "contract, so the default is 0; set your own to see its effect. The schedule is optimised net of it.")
    b1, b2 = st.columns([1, 5], vertical_alignment="center")
    b1.form_submit_button("Apply", type="primary")
    b2.caption("Nothing changes until you apply. A new duration, efficiency, degradation or grid fee re-optimises every day "
               "of the back-test (about 30 s the first time; settings seen before are instant).")

strategies = {"perfect_foresight": "actual"}
for m in ("production", "lightgbm"):                       # the model in production first; LightGBM = the previous single model
    if m in p and p[m].notna().any():
        strategies[f"forecast_{m}"] = m
strategies["naive_yesterday"] = "naive_d1"
HERO = "forecast_production" if "forecast_production" in strategies else "forecast_lightgbm"
LABEL = {"perfect_foresight": "Perfect foresight", "forecast_production": "Production forecast",
         "forecast_lightgbm": "LightGBM forecast (previous model)" if HERO == "forecast_production" else "LightGBM forecast",
         "naive_yesterday": "Naive (yesterday)"}
COLOR = {"perfect_foresight": T.TEXT_2, "forecast_production": T.ACCENT, "naive_yesterday": T.NEUTRAL,
         "forecast_lightgbm": T.MODEL["lightgbm"] if HERO == "forecast_production" else T.ACCENT}


@st.cache_data(show_spinner="Optimising daily schedules (about 30 s for a new duration/efficiency) …")
def run(dur: int, eff: float, deg: float, version: float | None, fee: float = 0.0) -> pd.DataFrame:
    """Daily revenue for a 1 MW battery. The schedule scales linearly with power, so power is applied outside."""
    pre = T.load_csv("battery_daily.csv")
    if (dur, round(eff, 2), deg, fee) == (2, 0.90, 0.0, 0.0) and pre is not None and set(strategies) <= set(pre.columns):
        return pre[["delivery_day", *strategies]]   # precomputed by run_all for the base case
    df = p.reset_index(drop=True).dropna(subset=list(strategies.values()))
    return B.simulate(df, B.Battery(power_mw=1.0, duration_h=dur, efficiency=eff, degradation_eur_mwh=deg, grid_fee_eur_mwh=fee), strategies)


daily = run(dur, eff, float(deg), T._mtime("predictions.csv"), float(fee)).copy()
daily[list(strategies)] *= power
if daily.empty:
    st.warning("No complete days to simulate.")
    st.stop()
bat = B.Battery(power_mw=power, duration_h=dur, efficiency=eff, degradation_eur_mwh=float(deg), grid_fee_eur_mwh=float(fee))
s = B.summarise(daily, bat)

_pl, _pn = s.loc[HERO, "pct_of_perfect"], s.loc["naive_yesterday", "pct_of_perfect"]
_hero_name = "production" if HERO == "forecast_production" else "LightGBM"
with top:
    T.header("Value", "What is flexibility worth?",
             "A battery buys in cheap hours and sells in expensive ones. Each day a small LP schedules charging on the schedule "
             "prices (perfect foresight, our forecast, or yesterday's prices) and the result is settled at actual day-ahead prices.",
             ["Price-taker", "≤ 1 cycle per day", "Day-ahead arbitrage", "Reserve revenue shown separately"],
             headline=(f"A {power:g} MW / {power * dur:g} MWh battery earns <b>€{s.loc[HERO, 'eur_per_mw_year'] / 1000:,.0f}k per MW-year</b> on the {_hero_name} "
                       f"forecast's schedule, <b>{_pl:.0f}%</b> of the perfect-foresight value; the naive rule gets {_pn:.0f}%."))

T.toc([("live", "Live days"), ("quarter", "15-minute trading"), ("day", "One day"), ("monthly", "Monthly & design"), ("risk", "Monte Carlo risk"), ("costs", "Costs & investment"), ("reserve", "Reserve")])

k = st.columns(len(s))
for col, name in zip(k, strategies):
    r = s.loc[name]
    T.kpi(col, LABEL[name], f"€{r['eur_per_mw_year'] / 1000:,.1f}k", f"per MW-year · {r['pct_of_perfect']:.0f}% of perfect",
          accent=name == HERO, spark=daily[name].rolling(30).mean().iloc[::7], spark_color=COLOR[name])

c1, c2 = st.columns([1, 1.5])
with c1, T.card(f"Forecasting recovers {100 * (_pl - _pn) / max(100 - _pn, 1e-9):.0f}% of the gap between naive and perfect", "EUR per MW-year · bars start at 0 · % of perfect foresight below the value"):
    names = list(strategies)
    vals = [s.loc[n, "eur_per_mw_year"] for n in names]
    fig = go.Figure(go.Bar(x=[LABEL[n] for n in names], y=vals, marker=dict(color=[COLOR[n] if n == HERO else T.NEUTRAL for n in names], cornerradius=5),
                           text=[f"€{v / 1000:,.1f}k<br><span style='font-size:12px'>{s.loc[n, 'pct_of_perfect']:.0f}%</span>"
                                 for n, v in zip(names, vals)],
                           textposition="outside", textfont=dict(family=T.MONO, color=T.TEXT, size=12),
                           hovertemplate="%{x}: <b>€%{y:,.0f}</b> / MW-yr<extra></extra>"))
    gain = s.loc[HERO, "eur_per_mw_year"] - s.loc["naive_yesterday", "eur_per_mw_year"]
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(title="EUR / MW-year", range=[0, max(vals) * 1.22])
    fig.update_xaxes(showspikes=False)
    T.chart(fig, 380, legend=False)
with c2, T.card("Cumulative revenue per MW", "Settled at actual day-ahead prices",
                T.legend_html([(LABEL[n], COLOR[n]) for n in strategies])):
    cum = daily.set_index("delivery_day")[list(strategies)].cumsum() / power
    fig = go.Figure()
    for name in strategies:
        fig.add_trace(go.Scatter(x=cum.index, y=cum[name], name=LABEL[name],
                                 line=dict(color=COLOR[name], width=2.6 if name == HERO else 1.6,
                                           dash="dot" if name == "perfect_foresight" else "solid"),
                                 hovertemplate=LABEL[name] + " <b>€%{y:,.0f}</b><extra></extra>"))
    fig.update_yaxes(title="EUR / MW", tickprefix="€")
    T.chart(fig, 380, legend=False)
T.takeaway(f"A {power:g} MW / {power * dur:g} MWh battery at {eff:.0%} efficiency earns <b>€{s.loc['perfect_foresight', 'eur_per_mw_year']:,.0f}"
           f"/MW-yr</b> with perfect foresight. The {_hero_name} forecast's schedule captures <b>{s.loc[HERO, 'pct_of_perfect']:.0f}%</b>, "
           f"the naive rule <b>{s.loc['naive_yesterday', 'pct_of_perfect']:.0f}%</b>: the forecast is worth <b>€{gain:,.0f} per MW-year</b>.",
           "action")

# --- live days: the same battery scheduled on each live forecast (src/live_battery.py) -----------------------------
_lb = T.load_csv("live_battery.csv")
_ls = LB.summary(_lb) if _lb is not None else None
if _ls:
    T.section("Live days: what the forecast actually earned", anchor="live",
              subtitle="Fixed 1 MW / 2 MWh / 90 % battery scheduled on each forecast made before gate closure, settled at the published prices")
    _br = T.load_csv("battery_results.csv")
    _bt = float(_br.set_index(_br.columns[0]).loc[HERO, "pct_of_perfect"]) if _br is not None and HERO in set(_br.iloc[:, 0]) else None
    k = st.columns(4)
    T.kpi(k[0], "Live revenue · forecast", f"€{_ls['forecast_eur']:,.0f}", f"{_ls['days']} days · {pd.Timestamp(_ls['first']):%d %b} to {pd.Timestamp(_ls['last']):%d %b}", accent=True)
    T.kpi(k[1], "Share of perfect foresight", f"{100 * _ls['capture']:.0f}%",
          f"back-test {_bt:.0f}%" if _bt is not None else "perfect foresight = 100 %")
    T.kpi(k[2], "Vs naive schedule", T.fmt_eur(_ls["forecast_eur"] - _ls["naive_eur"], 0), f"naive €{_ls['naive_eur']:,.0f} · forecast ahead on {_ls['beat_naive']} of {_ls['days']} days")
    T.kpi(k[3], "Annualised", f"€{_ls['eur_per_mw_year'] / 1000:,.1f}k", "per MW-year at the live rate")
    _u = _lb[~_lb["excluded"].astype(str).str.lower().eq("true")].copy()
    _u["delivery_day"] = pd.to_datetime(_u["delivery_day"])
    _lc = {"perfect": ("Perfect foresight", T.TEXT_2), "forecast": ("Live forecast", T.ACCENT), "naive": ("Naive (yesterday)", T.NEUTRAL)}
    with T.card("Cumulative live revenue per MW", "Each point adds one live day; days that ran with missing input prices are left out",
                T.legend_html([(v[0], v[1]) for v in _lc.values()])):
        fig = go.Figure()
        for key, (nm, col) in _lc.items():
            fig.add_trace(go.Scatter(x=_u["delivery_day"], y=_u[f"{key}_eur"].cumsum(), name=nm, mode="lines+markers",
                                     line=dict(color=col, width=2.6 if key == "forecast" else 1.6, dash="dot" if key == "perfect" else "solid"),
                                     marker=dict(size=6), hovertemplate=nm + " <b>€%{y:,.0f}</b><extra></extra>"))
        fig.update_yaxes(title="EUR / MW", tickprefix="€", rangemode="tozero")
        T.chart(fig, 320, legend=False)
    if _bt is not None:
        _gap = _bt - 100 * _ls["capture"]
        T.takeaway(f"On the live days the forecast's schedule captured <b>{100 * _ls['capture']:.0f}%</b> of the perfect-foresight value, "
                   f"against {_bt:.0f}% in the back-test. " + (
                       f"The {_gap:.0f}-point gap matches the live record: the forecast misses the daily shape and level more often than in the back-test. "
                       if _gap > 10 else "That is in line with the back-test. ")
                   + f"With {_ls['days']} days this is an early reading, not a verdict.", "insight" if _gap <= 10 else "warning")
    # H3: where the live value was lost, day by day (perfect foresight minus the forecast's schedule, both settled at the real prices)
    _u["lost_eur"] = (_u["perfect_eur"] - _u["forecast_eur"]).clip(lower=0)
    if _u["lost_eur"].sum() > 0:
        with T.card("What was lost, day by day", "Perfect-foresight revenue minus the forecast schedule's, EUR per MW · the darker bars "
                    "are the three costliest days"):
            _top = _u.nlargest(3, "lost_eur")
            fig = go.Figure(go.Bar(x=_u["delivery_day"], y=_u["lost_eur"],
                                   marker_color=[T.ACCENT if d in set(_top["delivery_day"]) else T.NEUTRAL for d in _u["delivery_day"]],
                                   customdata=_u[["forecast_eur", "perfect_eur"]].to_numpy(),
                                   hovertemplate="%{x|%d %b}: lost <b>€%{y:,.0f}</b> (forecast €%{customdata[0]:,.0f} of "
                                                 "€%{customdata[1]:,.0f})<extra></extra>"))
            fig.update_yaxes(title="EUR / MW", tickprefix="€", rangemode="tozero")
            T.chart(fig, 260, legend=False)
        _share = 100 * _top["lost_eur"].sum() / _u["lost_eur"].sum()
        _days = ", ".join(f"{d:%d %b} (€{v:,.0f})" for d, v in zip(_top["delivery_day"], _top["lost_eur"]))
        T.takeaway(f"The three costliest days were {_days}: <b>{_share:.0f}%</b> of everything lost on {len(_u)} live days. "
                   "Compare them with the Forecast page's live record to see whether the level or the daily shape was missed.",
                   "insight")

# --- 15-minute trading (src/experiments/battery_quarter.py) ---------------------------------------------------------
bq, bqc = T.load_csv("battery_quarter.csv"), T.load_json("battery_quarter_choice.json")
if bq is not None and bqc:
    T.section("15-minute trading", anchor="quarter",
              subtitle="Since October 2025 the market settles every quarter hour. Same battery (1 MW / 2 MWh / 90 %), every schedule settled at quarter-hour prices")
    _cv = bq[bq["split"] == "cv"].set_index("strategy")
    _ho = bq[bq["split"] == "holdout"].set_index("strategy")
    _lab = {"perfect_quarter": "Perfect foresight · quarters", "perfect_hourly": "Perfect foresight · hours",
            "forecast_quarter": "Forecast + shape · quarters", "forecast_hourly": "Forecast · hours", "naive_quarter": "Yesterday's quarters"}
    _order = [k for k in _lab if k in _cv.index]
    _gain_yr = 365 * bqc["gain_eur_per_day"]
    c1, c2 = st.columns([1.5, 1])
    with c1, T.card(f"Trading quarters instead of hours adds about €{_gain_yr / 1000:,.1f}k per MW-year with the forecast",
                    f"EUR per MW-year over {int(_cv.loc['forecast_quarter', 'days'])} days of January–July 2026 · % of the quarter-hour ceiling beside the bar",
                    help="Hourly schedules are held flat across their four quarters. The 100k headline above uses hourly prices over 2024-2026, a different period, so the levels differ."):
        vals = [_cv.loc[k, "eur_per_mw_year"] for k in _order]
        fig = go.Figure(go.Bar(y=[_lab[k] for k in _order], x=vals, orientation="h",
                               marker=dict(color=[T.ACCENT if k == "forecast_quarter" else T.NEUTRAL for k in _order], cornerradius=4),
                               text=[f"€{v / 1000:,.1f}k · {_cv.loc[k, 'pct_of_perfect_quarter']:.0f}%" for k, v in zip(_order, vals)],
                               textposition="outside", cliponaxis=False, textfont=dict(family=T.MONO, color=T.TEXT, size=12),
                               hovertemplate="%{y}: <b>€%{x:,.0f}</b> / MW-yr<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="EUR / MW-year", range=[0, max(vals) * 1.3])
        T.chart(fig, 330, legend=False)
    with c2:
        k = st.columns(2)
        T.kpi(k[0], "Ceiling: quarters vs hours", f"+{100 * (_cv.loc['perfect_quarter', 'eur_per_mw_year'] / _cv.loc['perfect_hourly', 'eur_per_mw_year'] - 1):.0f}%",
              "perfect foresight", accent=True)
        T.kpi(k[1], "Gain with the forecast", f"€{bqc['gain_eur_per_day']:.1f}/day", f"95% interval €{bqc['ci'][0]:.1f}–{bqc['ci'][1]:.1f}")
        if "forecast_quarter" in _ho.index:
            T.takeaway(f"The gain held in the Aug–Oct 2026 price surge: <b>€{_ho.loc['forecast_quarter', 'gain_vs_forecast_hourly_eur_per_day']:.1f} per day</b>, "
                       "smaller than in calmer months. Those months are shown for information only.", "insight")
    _extra = _cv.loc["perfect_quarter", "eur_per_mw_year"] - _cv.loc["perfect_hourly", "eur_per_mw_year"]
    T.takeaway("Quarter-hour prices swing most in the morning and evening ramps, so a battery that can switch within the hour earns more. "
               f"The forecast's within-hour shape captures <b>{100 * _gain_yr / max(_extra, 1e-9):.0f}%</b> of that extra value; the rest needs a sharper shape forecast.", "action")

# --- one day in detail ------------------------------------------------------------------------------
T.section("One day in detail", anchor="day", subtitle="How the battery is dispatched, and what each schedule earns")
days = sorted(p["delivery_day"].dt.date.unique())
best_day = pd.Timestamp(daily.loc[daily["perfect_foresight"].idxmax(), "delivery_day"]).date()
with T.controls("Day and schedule"):
    c1, c2, _ = st.columns([1, 1.6, 1])
    day = c1.date_input("Delivery day", days[-1], min_value=days[0], max_value=days[-1])
    strat = c2.segmented_control("Schedule", list(strategies), default=HERO, format_func=lambda n: LABEL[n]) \
        or HERO
g = p[p["delivery_day"].dt.date == day].dropna(subset=list(strategies.values()))
if len(g):
    net = B.schedule_day(g[strategies[strat]].to_numpy(dtype=float), bat)
    se = np.sqrt(bat.efficiency)
    soc = np.cumsum(np.where(net < 0, -net * se, -net / se))
    rev = float(np.sum(net * g["actual"].to_numpy()))
    hrs = g.index.strftime("%H:%M")
    with T.card(f"{pd.Timestamp(day):%A %d %B %Y} · {LABEL[strat]}",
                f"Revenue settled at actual prices: €{rev:,.0f} · best day in the back-test: {best_day:%d %b %Y}",
                T.legend_html([("Actual price", T.TEXT), ("Schedule price", COLOR[strat]), ("Charge", T.DOWN),
                               ("Discharge", T.UP), ("State of charge", T.VIOLET)])):
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.06)
        fig.add_trace(go.Scatter(x=hrs, y=g["actual"], name="actual", line=dict(color=T.TEXT, width=2.4),
                                 hovertemplate="actual <b>%{y:.1f}</b><extra></extra>"), 1, 1)
        if strat != "perfect_foresight":
            fig.add_trace(go.Scatter(x=hrs, y=g[strategies[strat]], name="schedule", line=dict(color=COLOR[strat], width=1.8, dash="dot"),
                                     hovertemplate="schedule price %{y:.1f}<extra></extra>"), 1, 1)
        fig.add_trace(go.Bar(x=hrs, y=net, marker=dict(color=np.where(net > 0, T.UP, T.DOWN), cornerradius=3), name="dispatch",
                             hovertemplate="%{y:+.2f} MW (+ sell / − buy)<extra></extra>"), 2, 1)
        fig.add_trace(go.Scatter(x=hrs, y=soc, name="SoC", line=dict(color=T.VIOLET, width=2, shape="hv"),
                                 hovertemplate="state of charge %{y:.2f} MWh<extra></extra>"), 2, 1)
        fig.update_yaxes(title="EUR/MWh", row=1, col=1)
        fig.update_yaxes(title="MW · MWh", row=2, col=1)
        T.chart(fig, 460, legend=False)
    dd = daily[pd.to_datetime(daily["delivery_day"]).dt.date == day]
    if len(dd):
        cols = st.columns(len(strategies))
        for col, name in zip(cols, strategies):
            T.kpi(col, LABEL[name], T.fmt_eur(float(dd[name].iloc[0]) / power, 0), "revenue this day · per MW",
                  accent=name == strat)


@st.cache_data(show_spinner="Building the average dispatch pattern …")
def dispatch_profile(dur: int, eff: float, deg: float, version: float | None) -> pd.DataFrame:
    """Mean net dispatch (MW per 1 MW battery, + = sell) by month x hour for the headline schedule."""
    b1 = B.Battery(power_mw=1.0, duration_h=dur, efficiency=eff, degradation_eur_mwh=deg)
    df = p.dropna(subset=[strategies[HERO]])
    rows = []
    for dday, g in df.groupby(df["delivery_day"].dt.date):
        if len(g) != 24:
            continue
        net = B.schedule_day(g[strategies[HERO]].to_numpy(dtype=float), b1)
        rows.append(pd.DataFrame({"month": pd.Timestamp(dday).to_period("M").to_timestamp(), "hour": g.index.hour, "net": net}))
    return pd.concat(rows).groupby(["month", "hour"])["net"].mean().unstack("hour") if rows else pd.DataFrame()


if strategies.get(HERO) in p:
    prof = dispatch_profile(dur, eff, float(deg), T._mtime("predictions.csv"))
    if len(prof):
        ch_h, dis_h = prof.mean().idxmin(), prof.mean().idxmax()
        with T.card(f"On average the battery charges around {ch_h}:00 and sells around {dis_h}:00",
                    f"Mean dispatch per MW of the {_hero_name} forecast's schedule, by month and hour · blue = buying, red = selling"):
            lim = float(np.nanmax(np.abs(prof.values)))
            fig = go.Figure(go.Heatmap(z=prof.values, x=[f"{h:02d}" for h in prof.columns], y=[m.strftime("%b %y") for m in prof.index], xgap=2, ygap=2,
                                       zmin=-lim, zmax=lim, colorscale=T.DIV, colorbar=dict(title=dict(text="MW", side="right")),
                                       hovertemplate="%{y} · %{x}:00<br>net <b>%{z:+.2f} MW</b><extra></extra>"))
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(title="hour", showspikes=False)
            fig.update_yaxes(showgrid=False, autorange="reversed")
            T.chart(fig, 120 + 22 * len(prof), legend=False)

# --- monthly + sensitivity -------------------------------------------------------------------------
T.section("When and how much", anchor="monthly", subtitle="Monthly revenue and sensitivity to battery design")
c1, c2 = st.columns([1.5, 1])
d = daily.copy()
d["month"] = pd.to_datetime(d["delivery_day"]).dt.to_period("M").dt.to_timestamp()
mo = d.groupby("month")[list(strategies)].sum() / power
with c1, T.card("Monthly revenue per MW", f"Perfect foresight (outline) vs the {_hero_name} forecast's schedule (filled)",
                T.legend_html([("Perfect foresight", T.TEXT_2), (LABEL[HERO], T.ACCENT)], "box")):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=mo.index, y=mo["perfect_foresight"], marker=dict(color="rgba(0,0,0,0)", line=dict(color=T.TEXT_2, width=1.2),
                         cornerradius=4), name="perfect", hovertemplate="perfect <b>€%{y:,.0f}</b><extra></extra>"))
    fig.add_trace(go.Bar(x=mo.index, y=mo[HERO], marker=dict(color=T.ACCENT, cornerradius=4), name=LABEL[HERO],
                         customdata=100 * mo[HERO] / mo["perfect_foresight"],
                         hovertemplate=LABEL[HERO] + " <b>€%{y:,.0f}</b> (%{customdata:.0f}% of perfect)<extra></extra>"))
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(title="EUR / MW", tickprefix="€")
    fig.update_xaxes(tickformat="%b %y")
    T.chart(fig, 340, legend=False)
sens = T.load_csv("battery_sensitivity.csv")
if sens is not None:
    with c2, T.card("Design sensitivity", "Perfect-foresight revenue (k€ / MW-yr) by duration and efficiency"):
        pf = sens[sens.strategy == "perfect_foresight"].pivot(index="duration_h", columns="efficiency", values="eur_per_mw_year") / 1000
        fig = go.Figure(go.Heatmap(z=pf.values, x=[f"{e:.0%}" for e in pf.columns], y=[f"{int(h)} h" for h in pf.index],
                                   colorscale=T.SEQ, xgap=3, ygap=3, showscale=False, text=np.round(pf.values, 0),
                                   texttemplate="%{text:.0f}", textfont=dict(family=T.MONO, size=13, color=T.TEXT),
                                   hovertemplate="%{y} · %{x}: <b>€%{z:.1f}k</b><extra></extra>"))
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title="round-trip efficiency", showspikes=False)
        fig.update_yaxes(title="duration", showgrid=False)
        T.chart(fig, 340, legend=False)
    fl = sens[(sens.strategy == "forecast_lightgbm") & (sens.efficiency == 0.9)]
    m = T.load_market()
    if m is not None:
        dspread = m["price_BG"].resample("D").agg(lambda x: x.max() - x.min())
        dspread.index = dspread.index.tz_localize(None)
        j = d.set_index(pd.to_datetime(d["delivery_day"]))["perfect_foresight"].to_frame().join(dspread.rename("spread")).dropna()
        qs = j.groupby(pd.qcut(j["spread"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"]), observed=True)["perfect_foresight"].mean() / power
        T.takeaway(f"Longer batteries capture more of the value with a forecast (LightGBM schedule: {', '.join(f'{int(r.duration_h)} h: {r.pct_of_perfect:.0f}%' for r in fl.itertuples())} "
                   f"at 90 % efficiency). Revenue is driven by the daily spread: €{qs.iloc[0]:,.0f} per MW on low-spread days vs "
                   f"<b>€{qs.iloc[-1]:,.0f}</b> on the highest-spread quarter of days.")


# --- Monte Carlo risk ---------------------------------------------------------------------------------------------
mc = T.load_json("mc_summary.json")
mcc = T.load_csv("mc_calibration.csv", parse_dates=["delivery_day"])
mcy = T.load_csv("mc_annual_draws.csv")
if mc and mcc is not None and mcy is not None:
    T.section("Revenue risk: Monte Carlo scenarios", anchor="risk", subtitle="How much could the forecast-driven schedule earn, and how far can the range be trusted? Fixed 1 MW / 2 MWh / 90 %, no degradation")
    meth = mc["chosen_method"]
    cal = mc["calibration"][meth]
    ann, nxt = mc["annual"], mc.get("next_day")
    k = st.columns(4)
    T.kpi(k[0], "Scenario-year median", f"€{ann['p50'] / 1000:,.0f}k", f"per MW-year · P5–P95 €{ann['p05'] / 1000:,.0f}k–€{ann['p95'] / 1000:,.0f}k", accent=True)
    T.kpi(k[1], "Back-test realised", f"€{ann['backtest_realised_eur_per_mw_year'] / 1000:,.0f}k", f"at the {100 * ann['backtest_realised_percentile']:.0f}th percentile of the scenarios")
    T.kpi(k[2], "Range check · P10–P90", f"{100 * cal['coverage_10_90_cv']:.0f}% CV", f"target 80% · holdout {100 * cal['coverage_10_90_holdout']:.0f}%",
          delta=T.delta_chip(100 * cal["coverage_10_90_holdout"] - 80, " pp holdout", good_when_up=True, digits=0))
    if nxt:
        T.kpi(k[3], "Tomorrow's revenue range", f"{'−' if nxt['p10'] < 0 else ''}€{abs(nxt['p10']):,.0f} to €{nxt['p90']:,.0f}", f"P10–P90 per MW · median €{nxt['p50']:,.0f} · expected at forecast €{nxt['expected_at_forecast']:,.0f}")
    c1, c2 = st.columns([1, 1.4])
    with c1, T.card(f"A scenario year earns €{ann['p05'] / 1000:,.0f}k–€{ann['p95'] / 1000:,.0f}k per MW (5th–95th percentile)",
                    f"{ann['n_years']:,} simulated years of 365 days · {ann['block_days']}-day blocks so bad regimes persist"):
        fig = go.Figure(go.Histogram(x=mcy["eur_per_mw_year"], nbinsx=40, marker=dict(color=T.rgba(T.ACCENT, .75), line=dict(color=T.SURFACE, width=1)),
                                     hovertemplate="€%{x:,.0f} per MW-year · %{y} scenarios<extra></extra>"))
        for x_, nm, col in ((ann["p05"], "P5", T.NEUTRAL), (ann["p50"], "median", T.TEXT_2), (ann["p95"], "P95", T.NEUTRAL)):
            fig.add_vline(x=x_, line=dict(color=col, width=1.4, dash="dot"), annotation_text=nm, annotation_font=dict(size=12, color=T.TEXT_2))
        fig.add_vline(x=ann["backtest_realised_eur_per_mw_year"], line=dict(color=T.AQUA, width=2.4),
                      annotation_text="back-test", annotation_position="top", annotation_font=dict(size=12, color=T.TEXT))
        fig.update_layout(bargap=0.04, hovermode="closest")
        fig.update_xaxes(title="annual revenue (EUR per MW-year)", tickprefix="€", showspikes=False)
        fig.update_yaxes(title="scenarios")
        T.chart(fig, 360, legend=False)
    cm = mcc[mcc["method"] == meth].sort_values("delivery_day").tail(120)
    with c2, T.card(f"Realised daily revenue sat inside the simulated P10–P90 range on {100 * cal['coverage_10_90']:.0f}% of back-test days",
                    f"Each day's range uses only errors known before that day · last {len(cm)} days shown · {cal['days']} days tested",
                    T.legend_html([("Realised", T.TEXT), ("P10–P90 range", T.rgba(T.ACCENT, .4)), ("Median", T.ACCENT)])):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cm["delivery_day"], y=cm["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=cm["delivery_day"], y=cm["p10"], fill="tonexty", fillcolor=T.rgba(T.ACCENT, .18), line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=cm["delivery_day"], y=cm["p50"], name="median", line=dict(color=T.ACCENT, width=1.6),
                                 hovertemplate="median <b>€%{y:,.0f}</b><extra></extra>"))
        out = ~cm["in_10_90"]
        fig.add_trace(go.Scatter(x=cm["delivery_day"], y=cm["realised"], mode="lines", name="realised", line=dict(color=T.TEXT, width=1.4),
                                 hovertemplate="realised <b>€%{y:,.0f}</b><extra></extra>"))
        fig.add_trace(go.Scatter(x=cm.loc[out, "delivery_day"], y=cm.loc[out, "realised"], mode="markers", name="outside range", showlegend=False,
                                 marker=dict(size=7, color=T.RED, line=dict(color=T.SURFACE, width=1.5)), hovertemplate="outside range <b>€%{y:,.0f}</b><extra></extra>"))
        fig.update_yaxes(title="EUR per MW-day", tickprefix="€")
        T.chart(fig, 360, legend=False)
    other = [m for m in mc["calibration"] if m != meth]
    alt = mc["calibration"][other[0]] if other else None
    T.takeaway(f"The range check passes on the CV months (<b>{100 * cal['coverage_10_90_cv']:.0f}%</b> vs 80% target) but is too narrow on the holdout "
               f"(<b>{100 * cal['coverage_10_90_holdout']:.0f}%</b>): the scenarios are built from recent misses and cannot anticipate a regime shift. "
               + (f"The generator was chosen on CV months only: a simpler one that draws error vectors independently of the schedule covered just "
                  f"{100 * alt['coverage_10_90_cv']:.0f}% because realised revenue falls systematically short of the revenue expected at forecast prices "
                  f"(the optimiser's curse: the schedule sells where the forecast is too high). " if alt else "")
               + f"Predicted loss probability per day averages {100 * cal['mean_predicted_prob_loss']:.0f}% against {100 * cal['realised_loss_rate']:.1f}% realised, so tails are conservative.",
               "warning")

# --- costs, filter, investment ------------------------------------------------------------------------------------
T.section("Costs and investment view", anchor="costs", subtitle="What wear costs, whether a confidence filter helps, and what the revenue means as a project")
dg, fl = T.load_csv("battery_degradation.csv"), T.load_csv("battery_filter.csv")
c1, c2 = st.columns(2)
if dg is not None:
    with c1, T.card("Degradation sensitivity", "Net revenue per MW-year for the 1 MW / 2 h / 90 % base case by wear cost per MWh · forecast = LightGBM schedule",
                    T.legend_html([(LABEL[n], COLOR[n]) for n in ("perfect_foresight", "forecast_lightgbm", "naive_yesterday")])):
        fig = go.Figure()
        for name in ("perfect_foresight", "forecast_lightgbm", "naive_yesterday"):
            g = dg[dg.strategy == name]
            fig.add_trace(go.Scatter(x=g["degradation_eur_mwh"], y=g["eur_per_mw_year"], mode="lines+markers", name=LABEL[name],
                                     line=dict(color=COLOR[name], width=2.6 if name == "forecast_lightgbm" else 1.6),
                                     marker=dict(size=8, line=dict(color=T.SURFACE, width=1.5)),
                                     hovertemplate=LABEL[name] + " <b>€%{y:,.0f}</b><extra></extra>"))
        fig.update_xaxes(title="degradation cost (EUR per MWh throughput)")
        fig.update_yaxes(title="EUR / MW-year", tickprefix="€")
        T.chart(fig, 320, legend=False)
if fl is not None:
    with c2, T.card("Does a confidence filter help?", "Stay idle if the expected daily profit is below a threshold · chosen on CV months only",
                    T.legend_html([("Walk-forward CV", T.BLUE), ("Holdout", T.ACCENT)], "box")):
        fig = go.Figure()
        for split, col, nm in (("cv", T.BLUE, "CV"), ("holdout", T.ACCENT, "holdout")):
            g = fl[fl.split == split]
            fig.add_trace(go.Bar(x=[f"€{int(m)}" for m in g["min_expected_profit"]], y=g["eur_per_mw_year"], name=nm,
                                 marker=dict(color=col, cornerradius=3), customdata=g["days_traded"],
                                 hovertemplate="threshold %{x}: <b>€%{y:,.0f}</b> · %{customdata} days traded<extra>" + nm + "</extra>"))
        lo = fl["eur_per_mw_year"].min()
        fig.update_layout(barmode="group", hovermode="closest")
        fig.update_xaxes(title="minimum expected profit per MW-day", showspikes=False)
        fig.update_yaxes(title="EUR / MW-year — axis does not start at 0", range=[lo * 0.97, fl["eur_per_mw_year"].max() * 1.01])
        T.chart(fig, 320, legend=False)
if dg is not None and fl is not None:
    d0, d15 = (dg[(dg.degradation_eur_mwh == v) & (dg.strategy == "forecast_lightgbm")]["eur_per_mw_year"].iloc[0] for v in (0, 15))
    T.takeaway(f"Each €5/MWh of wear cost removes about <b>€{(d0 - d15) / 3:,.0f}</b> per MW-year (a €15/MWh cost cuts €{d0:,.0f} to €{d15:,.0f}). "
               "The confidence filter changes nothing: Bulgarian daily spreads are large enough that the best threshold on the CV months is "
               "<b>zero</b>, i.e. the battery should trade every day.")

net_year = float(s.loc[HERO, "eur_per_mw_year"]) if HERO in s.index else float(s.iloc[0]["eur_per_mw_year"])
with T.controls("Investment assumptions (illustrative, not market quotes)"):
    i1, i2, i3, i4 = st.columns(4)
    capex = i1.slider("Capex (EUR per kWh installed)", 100, 700, 300, 10)
    opex = i2.slider("Opex (% of capex per year)", 0.0, 6.0, 2.0, 0.5)
    life = i3.slider("Lifetime (years)", 5, 20, 12, 1)
    disc = i4.slider("Discount rate (%)", 3.0, 15.0, 8.0, 0.5)
case = B.investment_case(net_year / power, power, dur, float(capex), float(opex), int(life), disc / 100)
if True:
    k = st.columns(5)
    T.kpi(k[0], "Net revenue", f"€{net_year / power / 1000:,.0f}k", f"per MW-year ({LABEL[HERO].lower()} schedule)", accent=True)
    T.kpi(k[1], "Simple payback", f"{case['payback_years']:.1f} yr" if np.isfinite(case["payback_years"]) else "never", f"capex €{case['capex_eur'] / 1e6:,.2f}M")
    T.kpi(k[2], "IRR", f"{100 * case['irr']:.1f}%" if np.isfinite(case["irr"]) else "n/a", f"vs {disc:.1f}% discount rate")
    T.kpi(k[3], "NPV", f"€{case['npv_eur'] / 1e6:,.2f}M", f"{life} years")
    T.kpi(k[4], "Break-even capex", f"€{case['breakeven_capex_eur_per_kwh']:,.0f}/kWh", "NPV = 0 · needs no capex assumption")
T.takeaway(f"At the chosen assumptions this {power:g} MW / {power * dur:g} MWh battery has an IRR of "
           f"<b>{100 * case['irr']:.1f}%</b> and pays back in <b>{case['payback_years']:.1f} years</b>. The robust number is the break-even capex "
           f"(<b>€{case['breakeven_capex_eur_per_kwh']:,.0f}/kWh</b>): any real offer below it has a positive NPV on <i>2023–2026 arbitrage revenue alone</i>, "
           "which is a back-test, not a promise.", "action")

# --- reserve capacity (indicative) ---------------------------------------------------------------------------------
rv, rm = T.load_csv("battery_reserve.csv"), T.load_csv("reserve_monthly.csv", parse_dates=["month"])
if rv is not None and rm is not None:
    T.section("Balancing reserve capacity (indicative)", anchor="reserve", subtitle="ENTSO-E contracted reserve prices for Bulgaria — a different revenue stream, with big caveats")
    T.takeaway("<b>Read with care.</b> The published reserve prices are constant for long stretches (e.g. FCR €10 → €50 → €25/MW/h), which points to "
               "<b>administered prices, not a competitive market</b>, so they can change with regulation. The markets are tiny: FCR about "
               f"{rv.set_index('product').loc['FCR (symmetric)', 'contracted_mw']:.0f} MW and aFRR-up about {rv.set_index('product').loc['aFRR up', 'contracted_mw']:.0f} MW "
               "are contracted, so one battery is a large share and a small fleet saturates them (the price-taker assumption fails). "
               "Only the capacity payment is counted; activation, state-of-charge management and prequalification are ignored.", "warning")
    @st.fragment                                               # moving the slider redraws this section, not the page
    def _reserve(rv: pd.DataFrame, rm: pd.DataFrame) -> None:
        with T.controls("Reserve assumption"):
            haircut = st.slider("Share of the year actually awarded and available (%)", 5, 100, 30, 5,
                                help="Capacity payment only accrues for the hours the battery is awarded and available. 100 % is the theoretical maximum.")
        c1, c2 = st.columns([1.5, 1])
        prices = [c for c in rm.columns if c.endswith(" price")]
        cols_ = {"FCR (symmetric) price": T.ACCENT, "aFRR up price": T.RED, "aFRR down price": T.BLUE, "mFRR up price": T.VIOLET}
        with c1, T.card("Contracted reserve capacity price", "Monthly average, EUR per MW per hour",
                        T.legend_html([(c.replace(" price", ""), cols_.get(c, T.MUTED)) for c in prices])):
            fig = go.Figure()
            for c in prices:
                fig.add_trace(go.Scatter(x=rm["month"], y=rm[c], name=c.replace(" price", ""), line=dict(color=cols_.get(c, T.MUTED), width=2, shape="hv"),
                                         hovertemplate=c.replace(" price", "") + " <b>€%{y:.1f}</b><extra></extra>"))
            fig.update_yaxes(title="EUR / MW / h")
            T.chart(fig, 320, legend=False)
        with c2:
            rv2 = rv.set_index("product")
            eur = rv2["capacity_eur_per_mw_year_100pct"] * haircut / 100
            with T.card("Reserve vs day-ahead arbitrage", f"EUR per MW-year at {haircut}% awarded · latest 12 months of prices"):
                fig = go.Figure(go.Bar(x=list(eur.index) + ["Day-ahead arbitrage"], y=list(eur.values) + [float(rv2["arbitrage_eur_per_mw_year"].iloc[0])],
                                       marker=dict(color=[T.AQUA] * len(eur) + [T.ACCENT], cornerradius=4),
                                       text=[f"€{v / 1000:,.0f}k" for v in list(eur.values) + [float(rv2['arbitrage_eur_per_mw_year'].iloc[0])]],
                                       textposition="outside", textfont=dict(family=T.MONO, size=11, color=T.TEXT_2),
                                       hovertemplate="%{x}: <b>€%{y:,.0f}</b> / MW-yr<extra></extra>"))
                fig.update_layout(hovermode="closest")
                fig.update_yaxes(title="EUR / MW-year", range=[0, max(eur.max(), rv2["arbitrage_eur_per_mw_year"].iloc[0]) * 1.2])
                fig.update_xaxes(showspikes=False)
                T.chart(fig, 250, legend=False)
        depth = rv.set_index("product")
        T.table(depth[["price_eur_mw_h", "contracted_mw", "fleet_mw_that_would_be_10pct_of_market"]].rename(columns={
            "price_eur_mw_h": "Price (€/MW/h, 12-mo avg)", "contracted_mw": "Contracted (MW)",
            "fleet_mw_that_would_be_10pct_of_market": "Fleet = 10 % of market (MW)"}).rename_axis("Product"),
            fmt={"Price (€/MW/h, 12-mo avg)": "{:.1f}", "Contracted (MW)": "{:.0f}", "Fleet = 10 % of market (MW)": "{:.1f}"},
            bars={"Contracted (MW)": T.AQUA})

    _reserve(rv, rm)

with st.expander("Assumptions and limitations"):
    st.markdown("""
- Day-ahead arbitrage in the base case: no intraday revenue; balancing reserve capacity is shown separately and indicatively.
- Price-taker: the battery does not move the price (fails for the thin reserve markets). Taxes are not modelled; degradation and the grid fee on charging are configurable costs.
- At most one full cycle per day; start and end each day empty; efficiency split equally between charge and discharge.
- Forecast schedules use the walk-forward forecasts (made before gate closure), settled at the actual price.
""")

T.next_steps([("views/0_Trader_Brief.py", "Trader brief", "Tomorrow's battery schedule and its revenue range."),
              ("views/3_Forecast.py", "Forecast", "How good the prices behind the schedule are."),
              ("views/7_About.py", "About and method", "Assumptions and limitations of the simulation.")])
