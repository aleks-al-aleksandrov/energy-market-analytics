"""Model Lab tab: Leaderboard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import theme as T
from i18n import tr


@st.cache_data(show_spinner=False)
def _mcs(split: str, models: tuple[str, ...], mtime: float) -> pd.Series:
    """C7: which models the Model Confidence Set (90%) keeps on daily MAE of this evaluation set; empty without predictions."""
    from src.evaluate import model_confidence_set
    pr = T.load_predictions()
    if pr is None:
        return pd.Series(dtype=bool)
    g = pr[pr["split"] == split]
    cols = [m for m in models if m in g]
    if len(cols) < 2:
        return pd.Series(dtype=bool)
    daily = g[cols].sub(g["actual"], axis=0).abs().groupby(g["delivery_day"]).mean()
    return model_confidence_set(daily, alpha=0.10)["in_set"]


@st.fragment
def _by_split(mc: pd.DataFrame, mh: pd.DataFrame) -> None:
    """The evaluation-set switch and what it changes (KPIs, table, skill intervals); a fragment, so a switch redraws only these."""
    split = st.segmented_control("Evaluation set", ["Walk-forward CV", "Final holdout"], default="Walk-forward CV") \
        or "Walk-forward CV"
    mt = mc if split.startswith("Walk") else mh
    best = mt["MAE"].idxmin()
    k = st.columns(4)
    T.kpi(k[0], "Best single model", T.MODEL_LABEL.get(best, best), split.lower(), accent=True)
    T.kpi(k[1], "Best MAE", T.fmt_eur(mt.loc[best, "MAE"], 2), f"RMSE {mt.loc[best, 'RMSE']:.1f}")
    T.kpi(k[2], "Skill vs naive", f"{100 * mt.loc[best, 'skill_vs_best_naive']:+.1f}%", "1 − MAE / MAE(naive · yesterday)")
    nsig = int(((pd.to_numeric(mt["DM_p"], errors="coerce") < 0.05) & (mt["skill_vs_best_naive"] > 0)).sum())
    T.kpi(k[3], "Significant improvements", f"{nsig} / {len(mt) - 1}", "Diebold-Mariano, 5 % level")
    show = pd.DataFrame({
        "MAE": mt["MAE"], "RMSE": mt["RMSE"],
        "Fold MAE ± sd": [f"{a:.1f} ± {b:.1f}" for a, b in zip(mt["MAE_fold_mean"], mt["MAE_fold_std"].fillna(0))],
        "Skill": 100 * mt["skill_vs_best_naive"], "DM p": pd.to_numeric(mt["DM_p"], errors="coerce"),
        "Significant": [("baseline" if pd.isna(pv) else "worse" if pv < 0.05 and sk < 0 else "better" if pv < 0.05 else "not significant")
                        for pv, sk in zip(pd.to_numeric(mt["DM_p"], errors="coerce"), mt["skill_vs_best_naive"])],
        "Spike-hour MAE": mt["MAE_spike_hours"], "Negative-hour MAE": mt["MAE_negative_hours"]}).sort_values("MAE")
    sc = T.load_csv("skill_confidence.csv")
    if sc is not None:
        sc = sc[sc.split == ("cv" if split.startswith("Walk") else "holdout")].set_index("variant")
        show["Skill 95% CI"] = [f"[{100 * sc.loc[i, 'skill_lo']:+.0f}%, {100 * sc.loc[i, 'skill_hi']:+.0f}%]".replace("-", "−") if i in sc.index and pd.notna(sc.loc[i, "skill_lo"]) else "—"
                                for i in show.index]
    _pm = T._mtime("predictions.csv")
    mcs = _mcs("cv" if split.startswith("Walk") else "holdout", tuple(mt.index), _pm) if _pm else pd.Series(dtype=bool)
    if len(mcs):
        show["Best set (MCS 90%)"] = ["in the set" if mcs.get(i, False) else "out" if i in mcs.index else "—" for i in show.index]
    show.index = [T.MODEL_LABEL.get(i, i) for i in show.index]
    show.index.name = "Model"

    def sig(v):
        t, k = {"better": ("better", "good"), "worse": ("worse", "bad"), "not significant": ("not significant", "neutral")}.get(v, ("baseline", "neutral"))
        mark = {"good": "✓ ", "bad": "✗ "}.get(k, "")               # the word carries the meaning; the mark is hidden from screen readers
        return (f"<span aria-hidden='true'>{mark}</span>" if mark else "") + tr(t), k

    T.table(show, fmt={"MAE": "{:.2f}", "RMSE": "{:.2f}", "Skill": "{:+.1f}%", "DM p": T.P_VALUE,
                       "Spike-hour MAE": "{:.1f}", "Negative-hour MAE": "{:.1f}"},
            bars={"MAE": T.ACCENT}, badges={"Significant": sig}, highlight=T.MODEL_LABEL.get(best, best))
    if len(mcs):
        _in = [T.MODEL_LABEL.get(i, i) for i in mcs.index[mcs]]
        T.takeaway(f"<b>Model Confidence Set:</b> on daily errors, {len(_in)} of {len(mcs)} models cannot be told apart from the best at the 90% level "
                   f"({', '.join(_in)}). The pairwise tests above compare each model with the naive; this one asks which models could be the best.",
                   "insight")

    if sc is not None and len(sc):
        with T.card("Skill vs the best naive baseline, with 95% intervals",
                    "Moving-block bootstrap over days · an interval crossing 0 means the gain is not distinguishable from noise",
                    T.legend_html([("Interval excludes 0", T.AQUA), ("Interval includes 0", T.NEUTRAL)], "box")):
            f = sc.dropna(subset=["skill_lo"]).sort_values("skill", ascending=False)
            ok = (f["skill_lo"] > 0)
            fig = go.Figure()
            labs_f = [T.MODEL_LABEL.get(i, i.replace("_", " ")) for i in f.index]
            for lab_, (_, rr), good in zip(labs_f, f.iterrows(), ok):
                col = T.AQUA if good else T.NEUTRAL
                fig.add_trace(go.Scatter(x=[100 * rr.skill_lo, 100 * rr.skill_hi], y=[lab_, lab_], mode="lines", line=dict(color=col, width=4),
                                         hoverinfo="skip", showlegend=False))
                fig.add_trace(go.Scatter(x=[100 * rr.skill], y=[lab_], mode="markers", marker=dict(size=12, color=col, line=dict(color=T.SURFACE, width=2)),
                                         showlegend=False, customdata=[[100 * rr.skill_lo, 100 * rr.skill_hi]],
                                         hovertemplate="%{y}: skill <b>%{x:+.1f}%</b> [%{customdata[0]:+.1f}, %{customdata[1]:+.1f}]<extra></extra>"))
            fig.add_vline(x=0, line=dict(color=T.MUTED, width=1))
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(title="skill vs naive (%)", showgrid=True, showspikes=False, zeroline=False)
            fig.update_yaxes(autorange="reversed", showgrid=False)
            T.chart(fig, 60 + 38 * len(f), legend=False)


def render() -> None:
    # ---- what actually runs in production since November 2026 (src/experiments/phase1_experiment.py, src/ensemble.py)
    p1 = T.load_csv("phase1_metrics.csv")
    if p1 is not None and {"ada4", "lgbm_monthly"} <= set(p1["model"]):
        _c, _h = p1[p1["split"] == "cv"].set_index("model"), p1[p1["split"] == "holdout"].set_index("model")
        _names = {"ada4": "Adaptive ensemble of four (in production)", "lear_weekly": "LEAR (per-hour lasso)",
                  "lgbm_asinh_weekly": "LightGBM on asinh prices, weekly refit", "lgbm_weekly": "LightGBM, weekly refit",
                  "lgbm_monthly": "LightGBM, monthly refit (previous model)"}
        _order = [m for m in _names if m in _c.index]
        T.section("In production: an adaptive ensemble of four models",
                  "Question: what forecasts tomorrow, and how good is it? LightGBM, Ridge, a level-adjusted LightGBM and LEAR, blended "
                  "by each one's error over the last 14 days. It replaced the single model because it passed the rule fixed in advance "
                  "on the walk-forward months.",
                  anchor="production")
        _t = pd.DataFrame({"CV MAE": _c.loc[_order, "MAE"], "CV skill": 100 * _c.loc[_order, "skill_vs_naive"],
                           "Aug–Oct 2026 MAE": _h["MAE"].reindex(_order), "Aug–Oct 2026 skill": 100 * _h["skill_vs_naive"].reindex(_order)})
        _t.index = [_names[m] for m in _order]
        _t.index.name = "Model"
        T.table(_t, fmt={"CV MAE": "{:.2f}", "CV skill": "{:+.1f}%", "Aug–Oct 2026 MAE": "{:.2f}", "Aug–Oct 2026 skill": "{:+.1f}%"},
                bars={"CV MAE": T.ACCENT}, highlight=_names["ada4"])
        T.takeaway(f"The ensemble cut the walk-forward error from €{_c.loc['lgbm_monthly', 'MAE']:.2f} to €{_c.loc['ada4', 'MAE']:.2f}. "
                   "Aug–Oct 2026 is shown for information only: those months were inspected while the ensemble was built, so the clean "
                   "test from here on is the live track record.", "warning")
        T.section("Every single model, on its own",
                  "Question: which model is best alone? Each refitted monthly, without the blend. These are the ensemble's "
                  "ingredients, so the winner here is not the model in production; the ensemble above beats each of them.",
                  anchor="single-models")
    mc, mh = T.load_csv("metrics_cv.csv"), T.load_csv("metrics_holdout.csv")
    if mc is None or mh is None:
        T.missing("Model metrics")
    else:
        mc, mh = mc.set_index("model"), mh.set_index("model")
        _by_split(mc, mh)
        c1, c2 = st.columns([1.2, 1])
        with c1, T.card("CV vs holdout", "Same models, two evaluation periods — the gap is the October-2026 level shift",
                        T.legend_html([("Walk-forward CV", T.BLUE), ("Final holdout", T.ACCENT)], "box")):
            order = mc["MAE"].sort_values().index
            labs = [T.MODEL_LABEL.get(i, i) for i in order]
            fig = go.Figure()
            for lab, i in zip(labs, order):
                fig.add_trace(go.Scatter(x=[mc.loc[i, "MAE"], mh.loc[i, "MAE"]], y=[lab, lab], mode="lines",
                                         line=dict(color=T.BORDER, width=4), hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=mc.loc[order, "MAE"], y=labs, mode="markers", name="CV",
                                     marker=dict(size=13, color=T.BLUE, line=dict(color=T.SURFACE, width=2)),
                                     hovertemplate="%{y} · CV <b>%{x:.2f}</b><extra></extra>"))
            fig.add_trace(go.Scatter(x=mh.loc[order, "MAE"], y=labs, mode="markers", name="holdout",
                                     marker=dict(size=13, color=T.ACCENT, line=dict(color=T.SURFACE, width=2)),
                                     hovertemplate="%{y} · holdout <b>%{x:.2f}</b><extra></extra>"))
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(title="MAE (EUR/MWh)", showgrid=True, showspikes=False)
            fig.update_yaxes(autorange="reversed", showgrid=False)
            T.chart(fig, 360, legend=False)
        ab = T.load_csv("ablation.csv")
        with c2, T.card("Feature-group ablation", "MAE change when one group is dropped (last 12 CV months)",
                        T.legend_html([("Hurts when removed", T.UP), ("Helps when removed", T.DOWN)], "box")):
            if ab is not None:
                ab = ab.iloc[1:].sort_values("delta_MAE")
                fig = go.Figure(go.Bar(y=ab["dropped"].str.replace("_", " "), x=ab["delta_MAE"], orientation="h",
                                       marker=dict(color=np.where(ab["delta_MAE"] > 0, T.UP, T.DOWN), cornerradius=4),
                                       text=[f"{v:+.2f}".replace("-", "−") for v in ab["delta_MAE"]], textposition="outside",
                                       textfont=dict(family=T.MONO, size=11, color=T.TEXT_2),
                                       hovertemplate="drop %{y}: <b>%{x:+.2f}</b><extra></extra>"))
                fig.update_layout(hovermode="closest")
                span = ab["delta_MAE"].max() - min(ab["delta_MAE"].min(), 0)
                fig.update_xaxes(title="Δ MAE (EUR/MWh)", showgrid=True, showspikes=False, zeroline=True, zerolinecolor=T.MUTED,
                                 range=[min(ab["delta_MAE"].min(), 0) - 0.25 * span, ab["delta_MAE"].max() + 0.25 * span])
                fig.update_yaxes(showgrid=False)
                T.chart(fig, 360, legend=False)
        c1, c2 = st.columns([1.2, 1])
        ot = T.load_csv("optuna_trials.csv")
        with c1, T.card("Optuna optimisation history", "TPE sampler, seed 42 · objective = MAE on the last 4 CV months",
                        T.legend_html([("Trial", T.NEUTRAL), ("Best so far", T.ACCENT)])):
            if ot is not None:
                ot = ot.sort_values("number")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=ot["number"], y=ot["value"], mode="markers", name="trial",
                                         marker=dict(color=T.NEUTRAL, size=8, line=dict(color=T.SURFACE, width=1)),
                                         hovertemplate="trial %{x}: %{y:.3f}<extra></extra>"))
                fig.add_trace(go.Scatter(x=ot["number"], y=ot["value"].cummin(), name="best", line=dict(color=T.ACCENT, width=2.4, shape="hv"),
                                         hovertemplate="best so far %{y:.3f}<extra></extra>"))
                fig.update_xaxes(title="trial")
                fig.update_yaxes(title="CV MAE")
                T.chart(fig, 300, legend=False)
        w = T.load_json("ensemble_weights.json")
        with c2, T.card("Ensemble weights", "Chosen on CV months only (grid on the simplex)"):
            if w:
                ws = pd.Series(w).sort_values()
                fig = go.Figure(go.Bar(y=[T.MODEL_LABEL.get(k_, k_) for k_ in ws.index], x=ws.values, orientation="h",
                                       marker=dict(color=[T.MODEL.get(k_, T.MUTED) for k_ in ws.index], cornerradius=4),
                                       text=[f"{100 * v:.0f}%" for v in ws.values], textposition="outside", textfont=dict(size=12, color=T.TEXT),
                                       hovertemplate="%{y}: <b>%{x:.2f}</b><extra></extra>"))
                fig.update_layout(hovermode="closest")
                fig.update_xaxes(range=[0, max(ws.values) * 1.2], title="weight", showspikes=False)
                fig.update_yaxes(showgrid=False)
                T.chart(fig, 300, legend=False)
        fx, fc_ = T.load_csv("fuel_experiment.csv"), T.load_json("feature_choice.json")
        if fx is not None:
            none = fx[fx.variant == "none"].set_index("model")["MAE"]
            with T.card("Do fuel and carbon prices help?",
                        f"MAE on CV months {fx['months'].iloc[0]} · fixed set of encodings · holdout never used · "
                        "dashed line = no fuel features",
                        T.legend_html([("LightGBM", T.ACCENT), ("Level-adjusted LightGBM", T.MAGENTA)], "box")):
                order = fx["variant"].drop_duplicates().tolist()
                fig = go.Figure()
                for mname, col in (("LightGBM", T.ACCENT), ("LightGBM · level-adj.", T.MAGENTA)):
                    g = fx[fx.model == mname].set_index("variant").reindex(order)
                    fig.add_trace(go.Bar(x=order, y=g["MAE"], name=mname, marker=dict(color=col, cornerradius=4),
                                         customdata=g["delta_vs_none"], hovertemplate="%{x}<br>MAE <b>%{y:.2f}</b> (%{customdata:+.2f} vs none)<extra>" + mname + "</extra>"))
                    fig.add_hline(y=none[mname], line=dict(color=col, dash="dash", width=1))
                lo = fx["MAE"].min()
                fig.update_layout(barmode="group", hovermode="closest")
                fig.update_yaxes(title="MAE (EUR/MWh) — axis does not start at 0", range=[lo - 0.6, fx["MAE"].max() + 0.4])
                fig.update_xaxes(showspikes=False)
                T.chart(fig, 330, legend=False)
            best = fx.loc[fx["delta_vs_none"].idxmin()]
            verdict = ("adopted" if fc_ and fc_.get("use_fuels") else "not adopted")
            T.takeaway(f"Fuel and carbon features were <b>{verdict}</b> by the pre-set rule (CV MAE with €{fc_['cv_mae_with_fuels']:.2f} vs without "
                       f"€{fc_['cv_mae_without_fuels']:.2f}). Across {len(order)} encodings the best change versus no fuel data is "
                       f"<b>{'+' if best['delta_vs_none'] > 0 else ''}{T.fmt_eur(best['delta_vs_none'], 2)}/MWh</b> ({best['variant']}, {best['model']}). Price lags and neighbour prices already carry "
                       "the fuel level, and the daily TTF history is only 16 months deep with a single high-gas episode that tree models cannot extrapolate "
                       "to. Re-test once a year of daily TTF has accumulated.", "warning")
        rm_, re_ = T.load_csv("robust_metrics.csv"), T.load_csv("robust_episodes.csv")
        if rm_ is not None:
            variants = [v for v in ("lightgbm", "lightgbm_level", "lightgbm_blend", "lightgbm_guarded", "lightgbm_levelshape", "lightgbm_linbase", "lightgbm_recency")
                        if v in set(rm_.variant)]
            lab_ = {"lightgbm": "LightGBM (baseline)", "lightgbm_level": "level-adjusted", "lightgbm_blend": "50/50 blend", "lightgbm_guarded": "guarded switch",
                    "lightgbm_levelshape": "level + shape", "lightgbm_linbase": "Ridge + tree", "lightgbm_recency": "recency-weighted"}
            with T.card("Regime robustness: do level-anchored models help?", "MAE on the CV months vs the final holdout (Aug–Oct 2026, dominated by the October surge). "
                        "A variant replaces the baseline only if it wins on CV by ≥ 0.1 with p < 0.05.",
                        T.legend_html([("Walk-forward CV", T.BLUE), ("Holdout", T.ACCENT)], "box")):
                fig = go.Figure()
                for split, col, nm in (("cv", T.BLUE, "CV"), ("holdout", T.ACCENT, "holdout")):
                    g = rm_[(rm_.split == split)].set_index("variant").reindex(variants)
                    fig.add_trace(go.Bar(x=[lab_[v] for v in variants], y=g["MAE"], name=nm, marker=dict(color=col, cornerradius=4),
                                         customdata=g["skill"], text=[f"{v:.1f}" for v in g["MAE"]], textposition="outside",
                                         textfont=dict(family=T.MONO, size=11, color=T.TEXT_2),
                                         hovertemplate="%{x}: MAE <b>%{y:.2f}</b> · skill %{customdata:+.1%}<extra>" + nm + "</extra>"))
                fig.update_layout(barmode="group", hovermode="closest")
                fig.update_yaxes(title="MAE (EUR/MWh)")
                fig.update_xaxes(showspikes=False)
                T.chart(fig, 330, legend=False)
            if re_ is not None and len(re_):
                with T.card("Level-shift episodes", "Months where the average price moved ≥ 25 % versus the previous three months · MAE in EUR/MWh"):
                    ep = re_.set_index("month")[["split", "price_change", "naive_d1", "lightgbm", "lightgbm_level", "lightgbm_blend"]].rename(columns={
                        "split": "Set", "price_change": "Price change", "naive_d1": "Naive", "lightgbm": "LightGBM", "lightgbm_level": "Level-adj.", "lightgbm_blend": "Blend"})
                    ep["Set"] = ep["Set"].str.upper()
                    ep.index.name = "Month"
                    T.table(ep, fmt={"Price change": "{:+.0%}", "Naive": "{:.1f}", "LightGBM": "{:.1f}", "Level-adj.": "{:.1f}", "Blend": "{:.1f}"})
            ch_ = T.load_json("robust_choice.json")
            T.takeaway(f"Pre-set rule: <b>{(ch_ or {}).get('variant', 'lightgbm')}</b> stays the headline model — no variant wins on the CV months. The level-anchored "
                       "variants lose a little on CV (the blend by only 0.08, p = 0.36) but gain about 3.5 MAE in the October surge, and in the earlier "
                       "level-shift episodes they mostly do not help. They are cheap insurance against extrapolation, not a tested improvement; "
                       "recency weighting is clearly worse on the holdout, and the level/shape candidate was added after the first results were seen.", "warning")
        T.takeaway("On CV every model beats the naive baseline significantly. On the holdout only Ridge and the level-adjusted "
                   "LightGBM hold up: the October-2026 price surge pushed prices above the training range, and tree models "
                   "and the MLP cannot extrapolate. The level-adjusted variant was added after this diagnosis, so its holdout "
                   "score is not a clean test.", "warning")
