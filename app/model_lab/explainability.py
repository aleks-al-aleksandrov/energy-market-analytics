"""Model Lab tab: Explainability."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import theme as T


def render() -> None:
    imp = T.load_csv("shap_importance.csv")
    sv = T.load_csv("shap_values_sample.csv")
    if imp is None:
        T.missing("SHAP results")
    else:
        def _grp(f):
            f = f.lower()
            if f.startswith("price_") or "spread" in f or "_lag" in f and "price" in f:
                return "Price history & neighbours"
            if any(t in f for t in ("hour", "dow", "month", "weekend", "holiday", "doy", "sin", "cos")):
                return "Calendar"
            if any(t in f for t in ("wind", "solar", "temp", "rad", "cloud")):
                return "Wind, solar & weather"
            if any(t in f for t in ("load", "resid")):
                return "Load & residual load"
            if any(t in f for t in ("gas", "ttf", "brent", "carbon", "fuel")):
                return "Fuels"
            return "Other"
        _g = imp.assign(group=imp["feature"].map(_grp)).groupby("group")["mean_abs_shap"].sum().sort_values()
        with T.card(f"{_g.index[-1]} drives {100 * _g.iloc[-1] / _g.sum():.0f}% of the model's total attribution",
                    "Mean |SHAP| summed over features in each group (grouping by feature name)"):
            fig = go.Figure(go.Bar(y=_g.index, x=_g.values, orientation="h", marker=dict(color=[T.ACCENT if i == len(_g) - 1 else T.NEUTRAL for i in range(len(_g))], cornerradius=4),
                                   text=[f"{100 * v / _g.sum():.0f}%" for v in _g.values], textposition="outside", textfont=dict(size=12, color=T.TEXT),
                                   hovertemplate="%{y}: <b>%{x:.1f}</b><extra></extra>"))
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(range=[0, _g.max() * 1.15], title="summed mean |SHAP| (EUR/MWh)", showspikes=False)
            fig.update_yaxes(showgrid=False)
            T.chart(fig, 60 + 36 * len(_g), legend=False)
        c1, c2 = st.columns([1, 1.4])
        with c1, T.card("Global importance", "Mean |SHAP| on the holdout (EUR/MWh)"):
            top = imp.head(12).iloc[::-1]
            fig = go.Figure(go.Bar(y=top["feature"], x=top["mean_abs_shap"], orientation="h",
                                   marker=dict(color=T.ACCENT, cornerradius=4),
                                   hovertemplate="%{y}: <b>%{x:.2f}</b><extra></extra>"))
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(showgrid=True, showspikes=False)
            fig.update_yaxes(showgrid=False)
            T.chart(fig, 460, legend=False)
        with c2, T.card("SHAP beeswarm", "Each dot = one hour · colour = feature value (blue low → red high)"):
            if sv is not None:
                order = sv.groupby("feature")["shap"].apply(lambda s: s.abs().mean()).sort_values().index
                rng = np.random.default_rng(0)
                fig = go.Figure()
                for i, feat in enumerate(order):
                    g = sv[sv.feature == feat]
                    fig.add_trace(go.Scattergl(x=g["shap"], y=i + rng.uniform(-0.32, 0.32, len(g)), mode="markers",
                                               marker=dict(size=4, color=g["value_pct"], cmin=0, cmax=1, opacity=0.75,
                                                           colorscale=[[0, T.BLUE], [0.5, "#8A8A99"], [1, T.RED]],
                                                           showscale=i == 0, colorbar=dict(title=dict(text=T.tr("value"), side="right"),
                                                                                          tickvals=[0, 1], ticktext=[T.tr("low"), T.tr("high")])),
                                               hovertemplate=feat + ": SHAP <b>%{x:.1f}</b><extra></extra>"))
                fig.update_layout(hovermode="closest")
                fig.update_yaxes(tickvals=list(range(len(order))), ticktext=list(order), showgrid=False)
                fig.update_xaxes(title="SHAP value (EUR/MWh)", zeroline=True, zerolinecolor=T.MUTED, showspikes=False)
                T.chart(fig, 460, legend=False)
        cases = T.load_csv("shap_cases.csv")
        c1, c2 = st.columns([1.4, 1])
        if cases is not None:
            with c1:
                case = st.segmented_control("Explain a single hour", cases["case"].unique().tolist(), default=cases["case"].iloc[0]) \
                    or cases["case"].iloc[0]
                g = cases[cases.case == case]
                base = g.base_value.iloc[0]
                g = g.sort_values("shap", key=abs, ascending=False)
                with T.card(f"Why the model predicted this · {case} hour",
                            f"{pd.Timestamp(g.timestamp_utc.iloc[0]).tz_convert(T.LOCAL_TZ):%d %b %Y %H:%M} · actual €{g.actual.iloc[0]:.1f} · "
                            f"model base value €{base:.1f}"):
                    fig = go.Figure(go.Waterfall(orientation="h", y=[f"{a} = {b:.1f}" for a, b in zip(g.feature, g.feature_value)][::-1]
                                                 + ["prediction"], x=list(g["shap"][::-1]) + [0],
                                                 measure=["relative"] * len(g) + ["total"], base=base,
                                                 increasing=dict(marker=dict(color=T.UP)), decreasing=dict(marker=dict(color=T.DOWN)),
                                                 totals=dict(marker=dict(color=T.ACCENT)), connector=dict(line=dict(color=T.BORDER, width=1)),
                                                 hovertemplate="%{y}: <b>%{x:+.1f}</b><extra></extra>"))
                    fig.update_layout(hovermode="closest")
                    fig.update_xaxes(title="EUR/MWh", showgrid=True, showspikes=False)
                    fig.update_yaxes(showgrid=False)
                    T.chart(fig, 420, legend=False)
        pdp = T.load_csv("pdp_residual_load.csv")
        if pdp is not None:
            with c2:
                with T.card("Partial dependence", "Average prediction while sweeping the residual-load forecast"):
                    fig = go.Figure(go.Scatter(x=pdp.iloc[:, 0], y=pdp.iloc[:, 1], line=dict(color=T.ACCENT, width=2.6, shape="spline"),
                                               fill="tozeroy", fillcolor=T.rgba(T.ACCENT, .08),
                                               hovertemplate="%{x:,.0f} MW → <b>%{y:.1f}</b><extra></extra>"))
                    fig.update_xaxes(title="residual load forecast (MW)")
                    fig.update_yaxes(title="avg predicted price", rangemode="normal")
                    T.chart(fig, 420, legend=False)
        T.takeaway("Drivers match market logic: yesterday's price at the same hour, D-1 prices in Romania and Hungary (market coupling), "
                   "the same-weekday price, day of week and residual load. No same-day actual quantity is a feature, so SHAP shows no sign of leakage.")
