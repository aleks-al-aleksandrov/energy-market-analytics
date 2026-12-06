"""Model Lab tab: Spike classifier."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
import theme as T


def render() -> None:
    cm = T.load_csv("classifier_metrics.csv")
    if cm is None:
        T.missing("Classifier results")
    else:
        kinds = [k_ for k_ in ("spike_rel", "spike", "cheap", "negative") if k_ in set(cm.kind)]
        with T.controls("Event"):
            kind = st.segmented_control("Event", kinds, default=kinds[0], label_visibility="collapsed",
                                        format_func=lambda s: {"spike_rel": "Spike vs recent level", "spike": "Spike above fixed € level",
                                                               "cheap": "Cheap hour (< €5)", "negative": "Negative price"}[s]) or kinds[0]
        r = cm[(cm.kind == kind) & (cm.split == "cv")].iloc[0]
        k = st.columns(4)
        T.kpi(k[0], "PR-AUC · CV", f"{r.pr_auc:.2f}", f"vs base rate {100 * r.base_rate:.1f}%", accent=True)
        T.kpi(k[1], "Precision", f"{100 * r.precision:.0f}%", "alarms that were real")
        T.kpi(k[2], "Recall", f"{100 * r.recall:.0f}%", "events caught")
        T.kpi(k[3], "Decision threshold", f"{r.threshold:.2f}", "min cost: miss = 5 × false alarm")
        c1, c2 = st.columns(2)
        pr = T.load_csv(f"classifier_{kind}_pr_curve.csv")
        with c1, T.card("Precision–recall curve", "CV months · dashed = no-skill (base rate)"):
            if pr is not None:
                fig = go.Figure(go.Scatter(x=pr["recall"], y=pr["precision"], line=dict(color=T.ACCENT, width=2.4), fill="tozeroy",
                                           fillcolor=T.rgba(T.ACCENT, .08), hovertemplate="recall %{x:.2f} · precision <b>%{y:.2f}</b><extra></extra>"))
                fig.add_hline(y=r.base_rate, line=dict(color=T.MUTED, dash="dash", width=1))
                fig.add_trace(go.Scatter(x=[r.recall], y=[r.precision], mode="markers", marker=dict(size=13, color=T.TEXT,
                                         line=dict(color=T.ACCENT, width=3)), hovertemplate="chosen threshold<extra></extra>"))
                fig.update_layout(hovermode="closest")
                fig.update_xaxes(title="recall", range=[0, 1], showspikes=False, showgrid=True)
                fig.update_yaxes(title="precision", range=[0, 1.02])
                T.chart(fig, 360, legend=False)
        ct = T.load_csv(f"classifier_{kind}_threshold_costs.csv")
        with c2, T.card("Business cost vs threshold", "Cost = 5 × missed events + 1 × false alarms (CV months)"):
            if ct is not None:
                b = ct.loc[ct.cost.idxmin()]
                fig = go.Figure(go.Scatter(x=ct["threshold"], y=ct["cost"], line=dict(color=T.UP, width=2.4), fill="tozeroy",
                                           fillcolor=T.rgba(T.UP, .06), hovertemplate="threshold %{x:.2f} · cost <b>%{y:,.0f}</b><extra></extra>"))
                fig.add_trace(go.Scatter(x=[b.threshold], y=[b.cost], mode="markers+text", text=["  " + T.tr(f"optimum {b.threshold:.2f}")],
                                         textposition="middle right", textfont=dict(color=T.TEXT, size=11),
                                         marker=dict(size=13, color=T.ACCENT, line=dict(color=T.SURFACE, width=2)), hoverinfo="skip"))
                fig.update_layout(hovermode="closest")
                fig.update_xaxes(title="probability threshold", showspikes=False)
                fig.update_yaxes(title="cost units")
                T.chart(fig, 360, legend=False)
        t = cm[cm.kind == kind].set_index("split").drop(columns="kind")
        t.index = t.index.str.upper()
        t.index.name = "Split"
        t = t.rename(columns={"events": "Events", "base_rate": "Base rate", "pr_auc": "PR-AUC", "threshold": "Threshold",
                              "precision": "Precision", "recall": "Recall"})
        T.table(t, fmt={"Events": "{:,.0f}", "Base rate": "{:.1%}", "PR-AUC": "{:.3f}", "Threshold": "{:.2f}",
                        "Precision": "{:.2f}", "Recall": "{:.2f}"})
        T.takeaway({"spike_rel": "<b>Spike vs recent level</b>: price above yesterday's average by more than the training-P95 excess. Because it is "
                                 "relative, the event rate stays near 7 % even after the autumn-2026 level shift, and PR-AUC is about 7× the base rate on the holdout.",
                    "spike": "<b>Fixed-EUR spike</b>: price above the training P95 level. After the 2026 price surge it is exceeded in 43 % of holdout hours, "
                             "so it stops being a spike signal — the level-relative definition fixes this.",
                    "cheap": "<b>Cheap hour</b> (price below €5): about ten times more events than strictly negative prices, so the classifier has "
                             "something to learn from — and it is the event a battery cares about when choosing when to charge.",
                    "negative": "<b>Negative price</b>: very few events on the holdout (8), so only the CV result is informative."}[kind] +
                   " Accuracy would be misleading on rare events, so PR-AUC is compared with the base rate and the threshold minimises an explicit cost "
                   "(missed event = 5 × false alarm).")
