"""Model Lab tab: Monitoring."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
import theme as T


def _reliability() -> None:
    """The pipeline's reliability target (src/slo.py, ADR-0003 #17): a promise about publishing, not about accuracy."""
    slo = T.load_json("slo.json")
    if not slo or not slo.get("days"):
        return
    share = 100 * float(slo["share"])
    missed = ", ".join(slo.get("missed_days", [])[-5:]) or "none"
    st.markdown(f"**Reliability target:** a live forecast complete by 11:30 Brussels time on D-1 on {slo['met']} of the last "
                f"{slo['days']} days ({share:.0f}%; target 98%). Latest days missed: {missed}.")


def render() -> None:
    _reliability()
    rm = T.load_csv("monitor_rolling_mae.csv", index_col=0, parse_dates=True)
    if rm is None:
        T.missing("Monitoring")
    else:
        lvl = rm["cv_level"].iloc[0]
        k = st.columns(3)
        T.kpi(k[0], "Current 30-day MAE", T.fmt_eur(rm["lightgbm"].iloc[-1]), f"CV level €{lvl:.1f}",
              delta=T.delta_chip(100 * (rm["lightgbm"].iloc[-1] / lvl - 1), "%", good_when_up=False), spark=rm["lightgbm"].tail(120))
        T.kpi(k[1], "Retrain trigger", T.fmt_eur(1.2 * lvl), "120 % of CV MAE for 14 days")
        T.kpi(k[2], "Alert days in back-test", f"{int(rm['retrain_alert'].sum())}", "three episodes")
        with T.card("Rolling 30-day MAE", "Shaded = days the retraining rule would have fired",
                    T.legend_html([("LightGBM", T.ACCENT), ("Naive · yesterday", T.NEUTRAL), ("Ensemble", T.AQUA), ("Trigger", T.UP)])):
            fig = go.Figure()
            al = rm["retrain_alert"] == 1
            if al.any():
                fig.add_trace(go.Bar(x=rm.index[al], y=[rm[["lightgbm", "naive_d1"]].max().max() * 1.05] * int(al.sum()),
                                     marker=dict(color=T.rgba(T.UP, .12)), width=86400000, hoverinfo="skip", name="alert"))
            for mname in [c for c in ("naive_d1", "ensemble", "lightgbm") if c in rm]:
                fig.add_trace(go.Scatter(x=rm.index, y=rm[mname], name=T.MODEL_LABEL[mname],
                                         line=dict(color=T.MODEL[mname], width=2.4 if mname == "lightgbm" else 1.5,
                                                   dash="dot" if mname.startswith("naive") else "solid"),
                                         hovertemplate=T.MODEL_LABEL[mname] + " <b>%{y:.1f}</b><extra></extra>"))
            fig.add_hline(y=1.2 * lvl, line=dict(color=T.UP, dash="dash", width=1))
            fig.update_layout(bargap=0)
            fig.update_yaxes(title="EUR/MWh")
            T.chart(fig, 360, legend=False)
        pm = T.load_csv("monitor_psi_by_month.csv")
        if pm is not None:
            with T.card("Feature drift (PSI vs training reference)", "< 0.1 stable · 0.1–0.25 moderate · > 0.25 significant shift"):
                piv = pm.pivot(index="feature", columns="month", values="psi")
                fig = go.Figure(go.Heatmap(z=piv.values.clip(0, 1), x=piv.columns, y=piv.index, zmin=0, zmax=1, xgap=2, ygap=2,
                                           customdata=piv.values, colorscale=[[0, "#16243A"], [0.1, "#1C5CAB"], [0.25, T.ACCENT],
                                                                              [0.6, T.UP], [1, "#B83A3A"]],
                                           colorbar=dict(title=dict(text="PSI", side="right")),
                                           hovertemplate="%{y} · %{x}<br>PSI <b>%{customdata:.2f}</b><extra></extra>"))
                fig.update_layout(hovermode="closest")
                fig.update_xaxes(showspikes=False)
                fig.update_yaxes(showgrid=False)
                T.chart(fig, 300, legend=False)
            st.caption("PSI compares each month with the full training years, so seasonal features (load, solar) also flag seasonal mix; "
                       "price features drifting in late 2026 is a genuine level shift.")
        T.takeaway("<b>Retraining rule:</b> retrain monthly on the expanding window; retrain immediately if the 30-day rolling MAE stays more "
                   "than 20 % above its CV level for 14 consecutive days, or a key feature's PSI exceeds 0.25.", "action")
