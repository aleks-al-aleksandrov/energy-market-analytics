"""Forecast: next-day card, back-test explorer with calibrated band, diagnostics, live track record."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import signature as S
import streamlit as st
import theme as T
from plotly.subplots import make_subplots

from src import config as C

T.setup("Forecast")
top = st.container()
nd = T.load_csv("forecast_next_day.csv")
T.model_notice(nd)
p = T.load_predictions()

rec_txt = ""
_live = T.live_record()
if _live:
    rec_txt = (f" Over its {_live['days']} live days so far its error was <b>€{_live['mae']:.0f}/MWh</b> against €{_live['mae_naive']:.0f} for the naive "
               f"'same hour yesterday' baseline.")
nd_txt = ""
if nd is not None and len(nd):
    nd_txt = (f"Tomorrow ({pd.Timestamp(nd['delivery_day'].iloc[0]):%d %b}) the model expects a base price of <b>€{nd['forecast_eur_mwh'].mean():.0f}/MWh</b> "
              f"(80% band €{nd['p10_eur_mwh'].mean():.0f}–{nd['p90_eur_mwh'].mean():.0f}).")
with top:
    T.header("Today", "Day-ahead price forecast",
             "Every forecast uses only what is known at gate closure (12:00 CET on D-1). The back-test is walk-forward: each month is predicted by a model trained on earlier data only.",
             ["Gate-closure information set", "Weekly retrain · 4-model ensemble", "Last 3 months = final holdout", "Bands: adaptive conformal"],
             headline=(nd_txt + rec_txt).strip())

T.confidence_banner()                                            # one line when the live check says watch / re-test
T.toc([("next-day", "Next day"), ("tomorrow", "Ask the market"), ("explorer", "Back-test explorer"), ("failures", "Where it fails"),
       ("live", "Live track record")])

# --- next-day forecast -------------------------------------------------------------------------------------------------------------------
if nd is not None and len(nd):
    T.section(f"Next-day forecast · delivery {pd.Timestamp(nd['delivery_day'].iloc[0]):%A %d %B %Y}", anchor="next-day", subtitle=
              f"Generated {nd['generated_at'].iloc[0]} Sofia time · model trained until {nd['model_trained_until'].iloc[0]}")
    T.data_gap_notice(nd)
    f = nd["forecast_eur_mwh"]
    hrs = pd.Series(T.hour_labels(nd["time_local"]), index=nd.index)      # delivery periods in Sofia time: "17–18"
    peak = f.iloc[7:19] if len(f) >= 19 else f
    has_actual = "actual_eur_mwh" in nd and nd["actual_eur_mwh"].notna().any()
    k = st.columns(5)
    T.kpi(k[0], "Base (24h avg)", T.fmt_eur(f.mean(), 0), f"band €{nd['p10_eur_mwh'].mean():.0f} – €{nd['p90_eur_mwh'].mean():.0f}", accent=True, spark=f)
    T.kpi(k[1], "Peak block 08–20", T.fmt_eur(peak.mean(), 0), "average of peak hours")
    T.kpi(k[2], "Highest hour", T.fmt_eur(f.max(), 0), hrs.iloc[int(f.values.argmax())])
    T.kpi(k[3], "Daily spread", T.fmt_eur(f.max() - f.min(), 0), "max − min · battery opportunity")
    if has_actual:
        err = nd["actual_eur_mwh"] - f
        T.kpi(k[4], "vs published price", T.fmt_eur(err.abs().mean()), f"MAE · bias {err.mean():+.0f} €/MWh", delta=T.delta_chip(100 * err.mean() / nd["actual_eur_mwh"].mean(), "%"))
    else:
        sp = nd["spike_probability"].max()
        level = C.spike_risk_level(sp)
        _defn = T.tr(f"P({nd['spike_definition'].iloc[0] if 'spike_definition' in nd else 'price > ' + format(nd['spike_threshold_eur'].iloc[0], '.0f')})")
        T.kpi(k[4], "Spike risk", f"{100 * sp:.0f}%", f"<span style='color:{T.RISK[level]}' aria-hidden='true'>●</span> {T.tr(level)} · {_defn}")
    T.trust_strip()                                              # live alarm + last scored day, next to tomorrow's numbers
    items = [("Forecast", T.ACCENT), ("10–90 % band (calibrated)", T.rgba(T.ACCENT, .4))] + ([("Level-adjusted cross-check", T.VIOLET)] if "forecast_level_eur_mwh" in nd else []) \
        + ([("Published price", T.TEXT)] if has_actual else [])
    with T.card("Tomorrow's hourly curve", "Point forecast with the calibrated 10–90 % band; bars below show the spike probability per hour",
                T.legend_html(items), help="The cross-check forecasts the deviation from yesterday's average: it tracks level shifts better but is noisier."):
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.82, 0.18], vertical_spacing=0.05)
        fig.add_trace(go.Scatter(x=hrs, y=nd["p90_eur_mwh"], line=dict(width=0), showlegend=False, hoverinfo="skip"), 1, 1)
        fig.add_trace(go.Scatter(x=hrs, y=nd["p10_eur_mwh"], fill="tonexty", fillcolor=T.rgba(T.ACCENT, .16), line=dict(width=0), name="P10–P90",
                                 customdata=nd["p90_eur_mwh"], hovertemplate="band %{y:.0f} – %{customdata:.0f}<extra></extra>"), 1, 1)
        if "forecast_level_eur_mwh" in nd:
            fig.add_trace(go.Scatter(x=hrs, y=nd["forecast_level_eur_mwh"], name="level-adjusted", line=dict(color=T.VIOLET, width=1.6),
                                     hovertemplate="level-adjusted %{y:.1f}<extra></extra>"), 1, 1)
        fig.add_trace(go.Scatter(x=hrs, y=f, name="forecast", mode="lines+markers", line=dict(color=T.ACCENT, width=2.6),
                                 marker=dict(size=8, color=T.ACCENT, line=dict(color=T.SURFACE, width=2)), hovertemplate="forecast <b>%{y:.1f}</b><extra></extra>"), 1, 1)
        if has_actual:
            fig.add_trace(go.Scatter(x=hrs, y=nd["actual_eur_mwh"], name="published", line=dict(color=T.TEXT, width=1.8), hovertemplate="published <b>%{y:.1f}</b><extra></extra>"), 1, 1)
        sp_ = nd["spike_probability"]
        fig.add_trace(go.Bar(x=hrs, y=sp_ * 100, name="spike prob.", marker=dict(color=[T.RISK[C.spike_risk_level(v)] for v in sp_], cornerradius=2),
                             hovertemplate="spike prob. <b>%{y:.0f}%</b><extra></extra>"), 2, 1)
        fig.update_yaxes(title="EUR/MWh", row=1, col=1)
        fig.update_yaxes(title="spike %", range=[0, 100], dtick=50, row=2, col=1)
        fig.update_xaxes(title="hour (Sofia time)", row=2, col=1)
        T.chart(fig, 430, legend=False)
    T.download(nd.set_index("time_local")[[c for c in nd.columns if c.startswith(("forecast", "p10", "p90", "spike"))]], "forecast-next-day", "Download tomorrow's forecast (CSV)", key="dl_nd")
    _xl = {"Hourly": nd[["time_local", "forecast_eur_mwh", "p10_eur_mwh", "p90_eur_mwh", "spike_probability"]].rename(columns={
        "time_local": "Hour (local)", "forecast_eur_mwh": "Forecast EUR/MWh", "p10_eur_mwh": "Low (P10) EUR/MWh",
        "p90_eur_mwh": "High (P90) EUR/MWh", "spike_probability": "Spike probability"}).round(3)}
    _q = T.load_csv("forecast_next_day_15min.csv")
    if _q is not None and len(_q) and str(_q["delivery_day"].iloc[0]) == str(nd["delivery_day"].iloc[0]):
        _xl["15-minute"] = _q[["time_local", "forecast_eur_mwh", "p10_eur_mwh", "p90_eur_mwh"]].rename(columns={
            "time_local": "Quarter (local)", "forecast_eur_mwh": "Forecast EUR/MWh", "p10_eur_mwh": "Low (P10) EUR/MWh",
            "p90_eur_mwh": "High (P90) EUR/MWh"}).round(3)
    _gap = int(pd.to_numeric(nd.get("price_gap_hours", pd.Series([0])), errors="coerce").fillna(0).max())
    _xl["About"] = pd.DataFrame({"Item": ["Delivery day", "Generated (Sofia time)", "Model trained until", "Band",
                                          "Missing price hours (last 72 h)", "Source"],
                                 "Value": [str(nd["delivery_day"].iloc[0]), str(nd["generated_at"].iloc[0]), str(nd["model_trained_until"].iloc[0]),
                                           "80 % range: the price should fall between Low and High in about 8 hours out of 10",
                                           _gap, "Bulgarian day-ahead forecast; prices in EUR/MWh; not trading advice"]})
    T.download_excel(_xl, f"forecast-{nd['delivery_day'].iloc[0]}", "Download tomorrow's forecast (Excel)", key="dlx_nd")
    # --- 15-minute forecast and today's model blend (both exist from the first retrain with the new pipeline) -----------------------
    _day = str(nd["delivery_day"].iloc[0])
    q15 = T.load_csv("forecast_next_day_15min.csv")
    ens = T.load_json("ensemble_live.json")
    has_q = q15 is not None and len(q15) and str(q15["delivery_day"].iloc[0]) == _day
    has_e = bool(ens) and ens.get("delivery_day") == _day and ens.get("weights")
    if has_q or has_e:
        cq, ce = st.columns([1.7, 1]) if has_q and has_e else (st.container(), st.container())
    if has_q:
        qt = q15["time_local"].str[-5:]
        hour_of = q15["time_local"].str[:13]
        swing = q15.groupby(hour_of.to_numpy())["forecast_eur_mwh"].agg(lambda v: v.max() - v.min())
        big = swing.idxmax()
        with cq, T.card(f"Inside the hour, prices move by up to €{swing.max():.0f} (at {big[-2:]}:00)",
                        "The market clears every 15 minutes. A second model adds the shape inside each hour; the four quarters still average to the hourly forecast",
                        T.legend_html([("15-minute forecast", T.ACCENT), ("Hourly forecast", T.NEUTRAL), ("10–90 % band", T.rgba(T.ACCENT, .4))]),
                        help="Quarter-hour error on the validation months: 24.3 EUR/MWh against 25.7 when every quarter is set to the hourly forecast."):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=qt, y=q15["p90_eur_mwh"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=qt, y=q15["p10_eur_mwh"], fill="tonexty", fillcolor=T.rgba(T.ACCENT, .16), line=dict(width=0), name="P10–P90",
                                     customdata=q15["p90_eur_mwh"], hovertemplate="band %{y:.0f} – %{customdata:.0f}<extra></extra>"))
            hourly_step = (q15["forecast_eur_mwh"] - q15["shape_eur_mwh"]) if "shape_eur_mwh" in q15 else q15.groupby(hour_of.to_numpy())["forecast_eur_mwh"].transform("mean")
            fig.add_trace(go.Scatter(x=qt, y=hourly_step, name="hourly", line=dict(color=T.NEUTRAL, width=1.6, shape="hv"),
                                     hovertemplate="hourly %{y:.1f}<extra></extra>"))
            fig.add_trace(go.Scatter(x=qt, y=q15["forecast_eur_mwh"], name="15-minute", line=dict(color=T.ACCENT, width=2.2),
                                     hovertemplate="15-minute <b>%{y:.1f}</b><extra></extra>"))
            fig.update_yaxes(title="EUR/MWh")
            fig.update_xaxes(title="time (local)", dtick=8)
            T.chart(fig, 360, legend=False)
        with cq:
            T.download(q15.set_index("time_local")[["forecast_eur_mwh", "p10_eur_mwh", "p90_eur_mwh"]], "forecast-next-day-15min",
                       "Download the 15-minute forecast (CSV)", key="dl_q15")
    if has_e:
        _names = {"lightgbm": "LightGBM", "ridge": "Ridge", "level": "LightGBM · level-adj.", "lear": "LEAR"}
        w = pd.Series(ens["weights"]).sort_values()
        top = w.idxmax()
        with ce, T.card(f"Tomorrow leans most on {_names.get(top, top)} ({100 * w.max():.0f}%)",
                        "Share of each model in the forecast, set by its error over the last 14 published days",
                        help="When prices leave the range the tree models were trained on, the models that can extrapolate take the weight automatically."):
            fig = go.Figure(go.Bar(x=100 * w.values, y=[_names.get(i, i) for i in w.index], orientation="h",
                                   marker=dict(color=[T.ACCENT if i == top else T.NEUTRAL for i in w.index], cornerradius=4),
                                   text=[f"{100 * v:.0f}%" for v in w.values], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: <b>%{x:.0f}%</b><extra></extra>"))
            fig.update_xaxes(title="share of the forecast (%)", range=[0, max(60, 100 * w.max() * 1.25)])
            T.chart(fig, 360 if has_q else 260, legend=False)
    if has_actual:
        T.takeaway(f"The forecast was <b>€{abs(err.mean()):.0f}/MWh {'below' if err.mean() > 0 else 'above'}</b> the published price on average. Under-forecasting in the autumn-2026 "
                   "price surge is the known weakness: trees cannot extrapolate above the price levels seen in training.", "warning")
else:
    T.missing("Next-day forecast (python -m src.predict_next_day)")
S.tomorrow_hero(st.container(), banner=False)                   # the clock, the ribbon and plain questions (moved from the Overview)

# --- back-test explorer ----------------------------------------------------------------------------------------------------------------------
if p is None:
    T.missing("Back-test predictions")
    st.stop()
T.section("Back-test explorer", anchor="explorer", subtitle="Pick any window from the walk-forward back-test")
models = [c for c in ("production", "lightgbm", "lightgbm_level", "lightgbm_blend", "ensemble", "ridge", "mlp", "naive_d1", "naive_w1", "lightgbm_nocapacity", "lightgbm_capacity",
                      "lightgbm_nofuel", "lightgbm_fuels") if c in p]
days = sorted(p["delivery_day"].dt.date.unique())
with T.controls("Window"):
    c1, c2, c3 = st.columns([1, 1, 2.4])
    day = c1.date_input("Start day", days[-7], min_value=days[0], max_value=days[-1])
    span = c2.segmented_control("Length", ["Day", "Week", "Month"], default="Week") or "Week"
    chosen = c3.multiselect("Models to compare", models, default=[m_ for m_ in ("production", "naive_d1") if m_ in models][:2] or models[:2], max_selections=4,
                            format_func=lambda m_: T.MODEL_LABEL.get(m_, m_), help="Up to four models keep the chart readable.")
n = {"Day": 1, "Week": 7, "Month": 30}[span]
w = p[(p["delivery_day"].dt.date >= day) & (p["delivery_day"].dt.date < day + pd.Timedelta(days=n))]
split = w["split"].iloc[0] if len(w) else ""
lo_c, hi_c = ("q10_cal", "q90_cal") if "q10_cal" in w.columns and w["q10_cal"].notna().any() else ("q10", "q90")
mae_sel = {m_: (w["actual"] - w[m_]).abs().mean() for m_ in chosen} if len(w) else {}
# only models with a back-test value in this window can be "closest" (the production ensemble's back-test ends 31 Oct 2026)
scored = {m_: v for m_, v in mae_sel.items() if pd.notna(v)}
best_sel = min(scored, key=scored.get) if scored else None
missing = [T.MODEL_LABEL.get(m_, m_) for m_ in chosen if m_ not in scored]
_period = (f"{'Final holdout' if split == 'holdout' else 'Walk-forward CV'} · {w['delivery_day'].min():%d %b} – {w['delivery_day'].max():%d %b %Y}"
           if len(w) else "No back-test hours in this window")
if missing and len(w):
    _period += " · no back-test values here for " + ", ".join(missing)
_band = "10–90 % band (conformal-calibrated quantiles)" if lo_c == "q10_cal" else "10–90 % band (LightGBM quantiles)"
with T.card(f"{T.MODEL_LABEL.get(best_sel, best_sel)} was closest in this {span.lower()} (MAE €{scored[best_sel]:.0f})" if best_sel else "Actual vs predicted",
            _period,
            T.legend_html([("Actual", T.TEXT)] + [(T.MODEL_LABEL.get(m_, m_), T.MODEL.get(m_, T.MUTED)) for m_ in chosen] + [(_band, T.rgba(T.ACCENT, .4))])):
    fig = go.Figure()
    if {lo_c, hi_c} <= set(w.columns) and w[lo_c].notna().any():
        fig.add_trace(go.Scatter(x=w.index, y=w[hi_c], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=w.index, y=w[lo_c], fill="tonexty", fillcolor=T.rgba(T.ACCENT, .10), line=dict(width=0), name="10–90 %", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=w.index, y=w["actual"], name="actual", line=dict(color=T.TEXT, width=2.4), hovertemplate="actual <b>%{y:.1f}</b><extra></extra>"))
    for m_ in chosen:
        fig.add_trace(go.Scatter(x=w.index, y=w[m_], name=T.MODEL_LABEL.get(m_, m_), line=dict(color=T.MODEL.get(m_, T.MUTED), width=1.8, dash="dot" if m_.startswith("naive") else "solid"),
                                 hovertemplate=T.MODEL_LABEL.get(m_, m_) + " %{y:.1f}<extra></extra>"))
    fig.update_yaxes(title="EUR/MWh")
    T.chart(fig, 420, legend=False)
if len(w) and chosen:
    cols = st.columns(len(chosen) + 1)
    base = (w["actual"] - w["naive_d1"]).abs().mean() if "naive_d1" in w else None
    for c, m_ in zip(cols, chosen):
        e = mae_sel[m_]
        if pd.isna(e):
            T.kpi(c, f"MAE · {T.MODEL_LABEL.get(m_, m_)}", "—", "no back-test values in this window")
            continue
        T.kpi(c, f"MAE · {T.MODEL_LABEL.get(m_, m_)}", T.fmt_eur(e), f"selected {span.lower()}", accent=m_ == "production",
              delta=T.delta_chip(100 * (e - base) / base, "% vs naive", good_when_up=False) if base and m_ != "naive_d1" else "")
    T.kpi(cols[-1], "Average price", T.fmt_eur(w["actual"].mean()), f"{len(w)} hours")

# --- diagnostics ----------------------------------------------------------------------------------------------------------------------------------
HM = "production" if "production" in p and p["production"].notna().any() else "lightgbm"
HM_LABEL = T.MODEL_LABEL[HM]
T.section("Where does the model fail?", anchor="failures", subtitle=f"{HM_LABEL} across the whole back-test (25 CV months + 3 holdout months)")
pp = p.dropna(subset=["actual", HM]).copy()
pp["err"] = pp["actual"] - pp[HM]
_sg = lambda v: f"{'−' if v < 0 else '+'}{abs(v):.0f}"      # noqa: E731  signed, with a real minus
pp["ae"] = pp["err"].abs()
pp["month_p"] = pp["delivery_day"].dt.to_period("M").dt.to_timestamp()
by_h = pp.groupby("hour")["err"].mean()
c1, c2 = st.columns([1.4, 1])
_mae_h = pp.groupby("hour")["ae"].mean()
_mae_m = pp.groupby("month_p")["ae"].mean().nlargest(2).index
with c1, T.card(f"The largest misses are at {_mae_h.idxmax()}:00 (MAE €{_mae_h.max():.0f}) and in {_mae_m[0]:%b %Y} and {_mae_m[1]:%b %Y}",
                "Mean absolute error (EUR/MWh) by hour of day and month · brighter = larger miss"):
    hm = pp.pivot_table(index="hour", columns="month_p", values="ae", aggfunc="mean")
    fig = go.Figure(go.Heatmap(z=hm.values, x=hm.columns, y=hm.index, colorscale=T.SEQ, xgap=1, ygap=1, colorbar=dict(title=dict(text="MAE", side="right")),
                               hovertemplate="%{x|%b %Y}, %{y}:00<br>MAE <b>%{z:.1f}</b><extra></extra>"))
    fig.update_layout(hovermode="closest")
    T.hour_axis(fig, "y", title=False, autorange="reversed", showgrid=False)
    fig.update_xaxes(showspikes=False, tickformat="%b %y")
    T.chart(fig, 380, legend=False)
with c2, T.card(f"Forecasts are too low by €{by_h.max():.0f} at {int(by_h.idxmax())}:00 and too high by €{abs(by_h.min()):.0f} at {int(by_h.idxmin())}:00 on average",
                "Mean error (actual − forecast) by hour: positive = forecast too low", T.legend_html([("Forecast too low", T.UP), ("Forecast too high", T.DOWN)], "box")):
    fig = go.Figure(go.Bar(x=by_h.index, y=by_h, name="mean error", marker=dict(color=np.where(by_h > 0, T.UP, T.DOWN), cornerradius=3),
                           hovertemplate="%{x}:00 · <b>%{y:+.1f}</b> EUR/MWh<extra></extra>"))
    fig.update_layout(hovermode="closest")
    T.hour_axis(fig, "x")
    fig.update_yaxes(title="EUR/MWh")
    T.chart(fig, 380, legend=False)

c1, c2 = st.columns(2)
q05, q95 = pp["err"].quantile([0.05, 0.95])
with c1, T.card(f"90% of hourly errors fall between {_sg(q05)} and {_sg(q95)} EUR/MWh", "Distribution of forecast errors (actual − forecast); bars cut at the 1st and 99th percentile"):
    lo1, hi1 = pp["err"].quantile([0.01, 0.99])
    fig = go.Figure(go.Histogram(x=pp["err"].clip(lo1, hi1), nbinsx=70, name="errors", marker=dict(color=T.ACCENT, line=dict(color=T.SURFACE, width=1)),
                                 hovertemplate="%{x:.0f} EUR/MWh: <b>%{y} hours</b><extra></extra>"))
    for v, txt in ((q05, "5 %"), (q95, "95 %"), (0, "")):
        fig.add_vline(x=v, line=dict(color=T.MUTED_DIM if v == 0 else T.TEXT_2, width=1, dash="solid" if v == 0 else "dash"), annotation_text=txt,
                      annotation_font=dict(size=12, color=T.TEXT_2))
    fig.update_layout(hovermode="closest", bargap=0.03)
    fig.update_xaxes(title="error (EUR/MWh)", showspikes=False)
    fig.update_yaxes(title="hours")
    T.chart(fig, 330, legend=False)
_lowp, _highp = pp[pp["actual"] < 150], pp[pp["actual"] >= 250]
with c2, T.card(f"Errors {'grow' if _highp['ae'].mean() > _lowp['ae'].mean() else 'do not grow'} with the price level: MAE €{_lowp['ae'].mean():.0f} when the price is below €150, €{_highp['ae'].mean():.0f} when it is above €250",
                "Forecast vs actual density; the dashed line is a perfect forecast"):
    lim = [float(min(pp["actual"].quantile(.005), pp[HM].quantile(.005))), float(max(pp["actual"].quantile(.995), pp[HM].quantile(.995)))]
    fig = go.Figure(go.Histogram2d(x=pp["actual"].clip(*lim), y=pp[HM].clip(*lim), nbinsx=55, nbinsy=55, showscale=False, hoverinfo="skip",
                                   colorscale=[[0, "rgba(0,0,0,0)"], [0.02, "#2A2110"], [0.3, "#A06C0F"], [1, "#FFE6B0"]]))
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=T.TEXT_2, width=1, dash="dash"), name="perfect forecast", hoverinfo="skip"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="actual (EUR/MWh)", range=lim, showspikes=False, showgrid=True)
    fig.update_yaxes(title="forecast (EUR/MWh)", range=lim, showgrid=False)
    T.chart(fig, 330, legend=False)

mon = pp.groupby("month_p").agg(lgb=("ae", "mean"), price=("actual", "mean"), naive=("naive_d1", lambda s: (pp.loc[s.index, "actual"] - s).abs().mean()))
hold = p.loc[p["split"] == "holdout", "delivery_day"].min()
worst = mon["lgb"].idxmax()
with T.card(f"The worst month is {worst:%b %Y} (MAE €{mon.loc[worst, 'lgb']:.0f} at an average price of €{mon.loc[worst, 'price']:.0f}): level shifts, not the daily shape, cause the biggest misses",
            "MAE per month · hover for the average price · shaded = holdout", T.legend_html([(HM_LABEL, T.ACCENT), ("Naive · yesterday", T.NEUTRAL)], "box")):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=mon.index, y=mon["naive"], name="naive", marker=dict(color=T.NEUTRAL, cornerradius=3), hovertemplate="naive MAE <b>%{y:.1f}</b><extra></extra>"))
    fig.add_trace(go.Bar(x=mon.index, y=mon["lgb"], name=HM_LABEL, marker=dict(color=T.ACCENT, cornerradius=3), customdata=mon["price"],
                         hovertemplate=HM_LABEL + " MAE <b>%{y:.1f}</b> · avg price %{customdata:.0f}<extra></extra>"))
    if pd.notna(hold):
        fig.add_vrect(x0=hold - pd.Timedelta(days=15), x1=mon.index.max() + pd.Timedelta(days=15), fillcolor=T.rgba(T.RED, .08), line_width=0, annotation_text="holdout",
                      annotation_position="top left", annotation_font=dict(size=12, color=T.TEXT_2))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="MAE (EUR/MWh)")
    fig.update_xaxes(tickformat="%b %y")
    T.chart(fig, 330, legend=False)

# --- live track record ---------------------------------------------------------------------------------------------------------------------------------
T.section("Live track record", anchor="live", subtitle="Forecasts generated before gate closure, scored against the published day-ahead prices")
tr, fl = T.load_csv("live_track_record.csv"), T.load_csv("forecast_log.csv")
if tr is not None and len(tr) and T.live_record():
    live = T.live_record()
    has_w = bool(live) and "mae_naive_w1" in live
    k = st.columns(5 if has_w else 4)
    _note = T.excluded_note(live) if live else ""
    T.kpi(k[0], "Days scored", f"{live['days'] if live else 0}", f"{pd.Timestamp(live['first']):%d %b} to {pd.Timestamp(live['last']):%d %b}" if live else "live forecasts only", accent=True)
    _wavg = lambda col, g=(live["frame"] if live else tr): (g[col] * g["hours"]).sum() / g["hours"].sum()        # noqa: E731
    mae_m, mae_n = live["mae"], live["mae_naive"]
    T.kpi(k[1], "Live MAE", T.fmt_eur(mae_m), f"naive €{mae_n:.1f}", delta=T.delta_chip(100 * (mae_m - mae_n) / mae_n, "% vs naive", good_when_up=False))
    if has_w:                                                   # a seasonal baseline: same hour, same weekday last week
        mae_w = live["mae_naive_w1"]
        T.kpi(k[-1], "Vs same weekday last week", T.fmt_eur(mae_w), "error of that baseline, EUR/MWh",
              delta=T.delta_chip(100 * (mae_m - mae_w) / mae_w, "% model vs this baseline", good_when_up=False))
    bl = T.load_csv("band_log.csv")                             # the adaptive band went live on the first logged raw band
    aci_from = str(bl["delivery_day"].min()) if bl is not None and len(bl) else None
    _fr = live["frame"]
    since = _fr[_fr["delivery_day"].astype(str) >= aci_from] if aci_from else _fr.iloc[0:0]
    sub = (f"target 80 % · adaptive band since {pd.Timestamp(aci_from):%d %b}: {100 * _wavg('coverage_10_90', since):.0f}%"
           if len(since) else "target 80 %")
    T.kpi(k[2], "Band coverage", f"{100 * _wavg('coverage_10_90'):.0f}%", sub)
    T.kpi(k[3], "Mean bias", f"{_wavg('bias'):+.1f}".replace("-", "−"), "actual − forecast, EUR/MWh")
    if _note:
        st.caption(f"{_note} Left out: {', '.join(pd.Timestamp(d).strftime('%d %b %Y') for d in live['excluded'])}. The chart below still shows it.")
    al = T.load_json("live_alarm.json")                        # pre-set live alarm (src/live_alarm.py)
    if al and al.get("status") in ("ok", "watch", "retest"):
        _sk, (_lo, _hi) = 100 * al["skill"], (100 * v for v in al["skill_ci95"])
        _facts = (f"over {al['days']} scored days ({pd.Timestamp(al['from']):%d %b} to {pd.Timestamp(al['to']):%d %b %Y}) the model is {_sg(_sk)}% vs naive "
                  f"(95% interval {_sg(_lo)}% to {_sg(_hi)}%; back-test {100 * al['backtest_skill']:.0f}%) and the band covered {100 * al['coverage']:.0f}% of hours.")
        _why = al["reason"]
        # translate the sentence with the English reason inside, then swap in each translated reason
        # (tr() leaves any text that already contains Cyrillic alone, so the reason cannot be translated first)
        _say = lambda txt, kind: T.takeaway(_swap(T.tr(txt)), kind)      # noqa: E731

        def _swap(txt: str) -> str:
            for r in al["reason"].split("; "):
                txt = txt.replace(r, T.tr(r))
            return txt
        if al["status"] == "retest":
            _say(f"<b>Live alarm: re-test.</b> By a rule fixed in advance, {_facts} The trigger: {_why}. "
                 "A re-test runs on the back-test months under a pre-set rule; the live record is never used to tune.", "warning")
        elif al["status"] == "watch":
            _say(f"<b>Live alarm: watch.</b> By a rule fixed in advance, {_facts} The trigger: {_why}.", "warning")
        else:
            _say(f"<b>Live alarm: within expectations.</b> By a rule fixed in advance, {_facts}", "insight")
    _leg = [("Model", T.ACCENT), ("Naive · yesterday", T.NEUTRAL)] + ([("Naive · same weekday last week", T.NAIVE_W1)] if has_w else [])
    with T.card("Daily error: model vs naive", "Mean absolute error per delivery day", T.legend_html(_leg, "box")):
        fig = go.Figure()
        fig.add_trace(go.Bar(x=tr["delivery_day"], y=tr["mae_naive"], name="naive", marker=dict(color=T.NEUTRAL, cornerradius=3)))
        if has_w:
            fig.add_trace(go.Bar(x=tr["delivery_day"], y=tr["mae_naive_w1"], name="naive weekly", marker=dict(color=T.NAIVE_W1, cornerradius=3)))
        fig.add_trace(go.Bar(x=tr["delivery_day"], y=tr["mae_model"], name="model", marker=dict(color=T.ACCENT, cornerradius=3)))
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="MAE (EUR/MWh)")
        T.chart(fig, 300, legend=False)
    # --- D2: the record by day type; one average hides a model that is too high on falling days and too low in surges ---
    _mr = T.load_csv("market_recent.csv")
    if _mr is not None and len(_mr):
        from src import readmodels as RM
        _t = pd.to_datetime(_mr["timestamp_utc"], utc=True).dt.tz_convert("Europe/Brussels")      # a delivery day is a CET day
        _daily = _mr.groupby(_t.dt.tz_localize(None).dt.normalize().to_numpy())["price_BG"].mean()
        _bt = RM.live_by_day_type(live["frame"], _daily)
        if len(_bt) >= 2:
            _w = _bt.loc[_bt["skill"].idxmin()]
            with T.card(f"By day type: the model does worst on {_w['type']} days ({_sg(100 * _w['skill'])}% vs naive over {int(_w['days'])} days)",
                        RM.DAY_TYPE_RULE, help="Few days per type: read the split as a pointer to where the errors come from, not as a verdict."):
                _tab = _bt.assign(skill=100 * _bt["skill"]).rename(columns={"type": "Day type", "days": "Days", "mae": "MAE model", "mae_naive": "MAE naive",
                                                                            "skill": "Skill vs naive", "bias": "Bias"}).set_index("Day type")
                T.table(_tab, fmt={"Days": "{:.0f}", "MAE model": "{:.1f}", "MAE naive": "{:.1f}", "Skill vs naive": "{:+.0f}%", "Bias": "{:+.1f}"})
                st.caption(T.tr("Bias = actual − forecast: negative means the forecast was too high."))
    # --- band score: coverage alone rewards a wide band; the interval score also charges for width (ADR-0004) -----------
    if live.get("band_days"):
        _is, _isn = live["interval_score"], live["interval_score_naive"]
        bt = tr.dropna(subset=["interval_score", "interval_score_naive"])
        with T.card(f"Band score: €{_is:.0f} for our band, €{_isn:.0f} for a naive band (lower is better)",
                    f"Interval score of the 80% band per day: its width plus 10 × how far prices landed outside it · prices fell "
                    f"below the band in {100 * live['below']:.0f}% of hours and rose above it in {100 * live['above']:.0f}% (target 10% each)",
                    T.legend_html([("Model band", T.ACCENT), ("Naive band", T.NEUTRAL)], "box"),
                    help="Naive band: the price at the same hour yesterday, widened by the 10th to 90th percentile of that rule's "
                         "errors in the same hour over the previous 90 days. A band only beats it by being narrow and still holding."):
            fig = go.Figure()
            fig.add_trace(go.Bar(x=bt["delivery_day"], y=bt["interval_score_naive"], name="Naive band", marker=dict(color=T.NEUTRAL, cornerradius=3)))
            fig.add_trace(go.Bar(x=bt["delivery_day"], y=bt["interval_score"], name="Model band", marker=dict(color=T.ACCENT, cornerradius=3)))
            fig.update_layout(barmode="group")
            fig.update_yaxes(title="Interval score (EUR/MWh)")
            T.chart(fig, 300, legend=False)
    # --- one live day: the forecast published before gate closure against the price that cleared ------------------------
    @st.fragment                                               # picking another day redraws this section, not the page
    def _live_day(lv: pd.DataFrame) -> None:
        _days = sorted(lv["delivery_day"].unique(), reverse=True)
        with T.controls("Live day"):
            _d = st.selectbox("Delivery day", _days, index=0, key="live_day",
                              format_func=lambda d: f"{pd.Timestamp(d):%a %d %b %Y}",
                              help="Every day here was forecast before the 12:00 CET auction closed, then scored against the published price.")
        g = lv[lv["delivery_day"] == _d]
        _mae, _naive = (g["actual"] - g["forecast"]).abs().mean(), (g["actual"] - g["naive"]).abs().mean()
        _inside = ((g["actual"] >= g["p10"]) & (g["actual"] <= g["p90"])).mean()
        with T.card(f"{pd.Timestamp(_d):%a %d %b}: the forecast missed by €{_mae:.0f} per MWh on average, naive by €{_naive:.0f}",
                    f"Forecast published before gate closure, with its 80% band, against the published day-ahead price · the band held in {100 * _inside:.0f}% of hours",
                    T.legend_html([("Actual price", T.TEXT), ("Published forecast", T.ACCENT), ("Naive · yesterday", T.NEUTRAL),
                                   ("80% band", T.rgba(T.ACCENT, .4))])):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=g["time"], y=g["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=g["time"], y=g["p10"], fill="tonexty", fillcolor=T.rgba(T.ACCENT, .12), line=dict(width=0),
                                     showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=g["time"], y=g["naive"], line=dict(color=T.NEUTRAL, width=1.6, dash="dot"),
                                     hovertemplate="naive %{y:.1f}<extra></extra>"))
            fig.add_trace(go.Scatter(x=g["time"], y=g["forecast"], line=dict(color=T.ACCENT, width=2.2),
                                     hovertemplate="forecast <b>%{y:.1f}</b><extra></extra>"))
            fig.add_trace(go.Scatter(x=g["time"], y=g["actual"], line=dict(color=T.TEXT, width=2.4),
                                     hovertemplate="actual <b>%{y:.1f}</b><extra></extra>"))
            fig.update_layout(hovermode="x unified")
            fig.update_yaxes(title="EUR/MWh")
            fig.update_xaxes(tickformat="%H:%M")
            T.chart(fig, 360, legend=False)

    lv = T.live_day_frame(fl, T.load_csv("market_recent.csv"))
    if lv is not None:
        _live_day(lv)
    # --- live score of each ensemble member and of the 15-minute forecast (src/live_scores.py) ---------------------------
    ld = T.load_csv("live_detail.csv")
    if ld is not None and len(ld):
        ld = ld[~ld["delivery_day"].astype(str).isin(T.live_excluded_days())]     # same days left out as everywhere else
        _mn = {"mae_lightgbm": "LightGBM", "mae_ridge": "Ridge", "mae_level": "LightGBM · level-adj.", "mae_lear": "LEAR"}
        _mc = [c for c in _mn if c in ld and ld[c].notna().any()]
        MIN_MEMBER_DAYS = 7                                        # a couple of days says nothing about which member is better
        _n_common = len(ld.dropna(subset=_mc)) if _mc else 0
        if _mc and _n_common < MIN_MEMBER_DAYS:
            st.caption(f"Each ensemble member's own live error is shown once {MIN_MEMBER_DAYS} days are scored; so far {_n_common}.")
        _mc = _mc if _mc and _n_common >= MIN_MEMBER_DAYS else []
        has_qd = "mae_quarter" in ld and ld["mae_quarter"].notna().any()
        c1, c2 = st.columns([1.4, 1]) if _mc and has_qd else (st.container(), st.container())
        if _mc:
            _ldc = ld.dropna(subset=_mc)                               # compare the models on the same days only
            mm = _ldc[_mc].mean().sort_values()
            best_m = mm.index[0]
            nd_m = len(_ldc)
            with c1, T.card(f"Live so far, {_mn[best_m]} has been closest (€{mm.iloc[0]:.1f}); days scored: {nd_m}",
                            "Average miss of each model in the ensemble on the live days, EUR/MWh · lower is better",
                            help="The ensemble weights follow these errors over the last 14 days. A handful of days says little about which model is better."):
                fig = go.Figure(go.Bar(x=mm.values, y=[_mn[c] for c in mm.index], orientation="h",
                                       marker=dict(color=[T.ACCENT if c == best_m else T.NEUTRAL for c in mm.index], cornerradius=4),
                                       text=[f"€{v:.1f}" for v in mm.values], textposition="outside", cliponaxis=False,
                                       hovertemplate="%{y}: <b>€%{x:.1f}</b><extra></extra>"))
                fig.update_yaxes(autorange="reversed")
                fig.update_xaxes(title="MAE (EUR/MWh)", range=[0, mm.max() * 1.3])
                T.chart(fig, 260, legend=False)
        if has_qd:
            qd = ld.dropna(subset=["mae_quarter", "mae_quarter_flat"])
            gain = qd["mae_quarter_flat"].mean() - qd["mae_quarter"].mean()
            with c2:
                k = st.columns(2)
                T.kpi(k[0], "15-minute live MAE", T.fmt_eur(qd["mae_quarter"].mean()), f"days scored: {len(qd)}", accent=True)
                T.kpi(k[1], "Without the shape", T.fmt_eur(qd["mae_quarter_flat"].mean()), "every quarter = its hour",
                      delta=T.delta_chip(-gain, " EUR/MWh", good_when_up=False))
                T.takeaway(f"Live, the within-hour shape has lowered the 15-minute error by €{gain:.1f}/MWh. In the back-test it lowered it by €1.4." if gain > 0
                           else f"Live, the within-hour shape has not lowered the 15-minute error yet (€{-gain:.1f}/MWh worse). In the back-test it lowered it by €1.4.", "insight")
else:
    n_log = 0 if fl is None else len(fl)
    st.markdown(f"<div class='empty' role='status'><div class='empty-icon' aria-hidden='true'>◌</div><div><b>The live track record is still empty.</b><br>"
                f"<span>Every forecast of the daily run is logged ({n_log} hours so far). Only runs made before "
                f"12:00 CET on the day before delivery count as live, which the daily GitHub Action does automatically. "
                f"Scores appear here once the published prices for those days are available.</span></div></div>", unsafe_allow_html=True)

T.next_steps([("views/0_Trader_Brief.py", "Trader brief", "Tomorrow's forecast turned into actions."),
              ("views/4_Weather_Uncertainty.py", "Weather uncertainty", "Does better weather knowledge improve the forecast?"),
              ("views/5_Model_Lab.py", "Model lab", "Leaderboard, SHAP, calibration, drift.")])
