"""Model Lab (Data Scientist view): leaderboard, SHAP, calibration, classifier, monitoring."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import theme as T
from i18n import tr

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

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Leaderboard", "Explainability", "Probabilistic", "Spike classifier", "Monitoring", "History"])

# ================================================================== leaderboard
with tab1:
    # ---- what actually runs in production since November 2026 (src/experiments/phase1_experiment.py, src/ensemble.py)
    p1 = T.load_csv("phase1_metrics.csv")
    if p1 is not None and {"ada4", "lgbm_monthly"} <= set(p1["model"]):
        _c, _h = p1[p1["split"] == "cv"].set_index("model"), p1[p1["split"] == "holdout"].set_index("model")
        _names = {"ada4": "Adaptive ensemble of four (in production)", "lear_weekly": "LEAR (per-hour lasso)",
                  "lgbm_asinh_weekly": "LightGBM on asinh prices, weekly refit", "lgbm_weekly": "LightGBM, weekly refit",
                  "lgbm_monthly": "LightGBM, monthly refit (previous model)"}
        _order = [m for m in _names if m in _c.index]
        T.section("In production: an adaptive ensemble of four models",
                  "LightGBM, Ridge, a level-adjusted LightGBM and LEAR, blended by each one's error over the last 14 days. "
                  "It replaced the single model because it passed the rule fixed in advance on the walk-forward months.",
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
        T.section("Every single model, on its own", "The earlier comparison of individual models, each refitted monthly.", anchor="single-models")
    mc, mh = T.load_csv("metrics_cv.csv"), T.load_csv("metrics_holdout.csv")
    if mc is None or mh is None:
        T.missing("Model metrics")
    else:
        mc, mh = mc.set_index("model"), mh.set_index("model")
        split = st.segmented_control("Evaluation set", ["Walk-forward CV", "Final holdout"], default="Walk-forward CV") \
            or "Walk-forward CV"
        mt = mc if split.startswith("Walk") else mh
        best = mt["MAE"].idxmin()
        k = st.columns(4)
        T.kpi(k[0], "Best model", T.MODEL_LABEL.get(best, best), split.lower(), accent=True)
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
        show.index = [T.MODEL_LABEL.get(i, i) for i in show.index]
        show.index.name = "Model"

        def sig(v):
            t, k = {"better": ("✓ better", "good"), "worse": ("✗ worse", "bad"), "not significant": ("not significant", "neutral")}.get(v, ("baseline", "neutral"))
            return tr(t), k

        T.table(show, fmt={"MAE": "{:.2f}", "RMSE": "{:.2f}", "Skill": "{:+.1f}%", "DM p": "{:.3g}",
                           "Spike-hour MAE": "{:.1f}", "Negative-hour MAE": "{:.1f}"},
                bars={"MAE": T.ACCENT}, badges={"Significant": sig}, highlight=T.MODEL_LABEL.get(best, best))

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

# ================================================================== explainability
with tab2:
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
                                                           showscale=i == 0, colorbar=dict(title=dict(text="value", side="right"),
                                                                                          tickvals=[0, 1], ticktext=["low", "high"])),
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

# ================================================================== probabilistic
with tab3:
    qm = T.load_csv("quantile_metrics.csv")
    qh = T.load_csv("quantile_by_hour.csv", index_col=0)
    if qm is None:
        T.missing("Quantile forecast")
    else:
        q = qm.set_index("split")
        k = st.columns(4)
        T.kpi(k[0], "10–90 % coverage · CV", f"{100 * q.loc['cv', 'coverage_10_90']:.0f}%", "target 80 %",
              delta=T.delta_chip(100 * q.loc['cv', 'coverage_10_90'] - 80, " pp", good_when_up=True, digits=0))
        T.kpi(k[1], "10–90 % coverage · holdout", f"{100 * q.loc['holdout', 'coverage_10_90']:.0f}%", "target 80 %",
              delta=T.delta_chip(100 * q.loc['holdout', 'coverage_10_90'] - 80, " pp", good_when_up=True, digits=0))
        T.kpi(k[2], "Mean band width", T.fmt_eur(q.loc["cv", "mean_band_width"], 0), "CV · EUR/MWh")
        T.kpi(k[3], "Pinball loss q50", f"{q.loc['cv', 'pinball_q50']:.2f}", f"holdout {q.loc['holdout', 'pinball_q50']:.2f}")
        qc = T.load_csv("quantile_conformal.csv")
        if qc is not None:
            ch = qc[qc.chosen].iloc[0]["variant"]
            with T.card("Conformal recalibration of the 10–90 % band",
                        f"Share of outcomes inside the band · window chosen on CV months only ({ch}) · target 80 %",
                        T.legend_html([("Walk-forward CV", T.BLUE), ("Final holdout", T.ACCENT)], "box")):
                order = ["raw quantile band"] + [v for v in qc["variant"].drop_duplicates() if v.startswith("conformal")]
                fig = go.Figure()
                for split, col, nm in (("cv", T.BLUE, "CV"), ("holdout", T.ACCENT, "holdout")):
                    g = qc[qc.split == split].set_index("variant").reindex(order)
                    fig.add_trace(go.Bar(x=[o.replace("conformal ", "") if o != "raw quantile band" else "raw band" for o in order],
                                         y=100 * g["coverage"], name=nm, marker=dict(color=col, cornerradius=4),
                                         customdata=g["width"], text=[f"{100 * v:.0f}%" for v in g["coverage"]], textposition="outside",
                                         textfont=dict(family=T.MONO, size=11, color=T.TEXT_2),
                                         hovertemplate="%{x}: <b>%{y:.1f}%</b> inside · mean width €%{customdata:.0f}<extra>" + nm + "</extra>"))
                fig.add_hline(y=80, line=dict(color=T.TEXT_2, dash="dash", width=1))
                fig.update_layout(barmode="group", hovermode="closest")
                fig.update_yaxes(title="% of outcomes inside the band", range=[0, 100])
                fig.update_xaxes(title="calibration window (days of recent out-of-sample misses)", showspikes=False)
                T.chart(fig, 320, legend=False)
        c1, c2 = st.columns(2)
        with c1, T.card("Calibration", "Share of outcomes below each quantile forecast · on the diagonal = calibrated",
                        T.legend_html([("Walk-forward CV", T.BLUE), ("Holdout", T.ACCENT)])):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=T.MUTED, dash="dash", width=1), hoverinfo="skip"))
            for split, col in (("cv", T.BLUE), ("holdout", T.ACCENT)):
                r = q.loc[split]
                fig.add_trace(go.Scatter(x=[0.1, 0.5, 0.9], y=[r.share_below_q10, r.share_below_q50, r.share_below_q90],
                                         mode="lines+markers", marker=dict(size=11, line=dict(color=T.SURFACE, width=2)),
                                         line=dict(color=col, width=2.4), hovertemplate="nominal %{x} → observed <b>%{y:.2f}</b><extra></extra>"))
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(title="nominal quantile", range=[0, 1], showspikes=False, showgrid=True)
            fig.update_yaxes(title="observed share below", range=[0, 1])
            T.chart(fig, 380, legend=False)
        if qh is not None:
            with c2, T.card("Band width and coverage by hour", "Bars = width of the 10–90 % band · line = coverage (target 80 %)",
                            T.legend_html([("Band width (EUR/MWh)", T.ACCENT), ("Coverage", T.BLUE)])):
                fig = go.Figure()
                fig.add_trace(go.Bar(x=qh.index, y=qh["band_width"], marker=dict(color=T.rgba(T.ACCENT, .75), cornerradius=3),
                                     name="width", hovertemplate="%{x}:00 width <b>%{y:.0f}</b><extra></extra>"))
                fig.add_trace(go.Scatter(x=qh.index, y=qh["coverage_10_90"] * qh["band_width"].max(), mode="lines+markers",
                                         line=dict(color=T.BLUE, width=2), marker=dict(size=5), customdata=100 * qh["coverage_10_90"],
                                         name="coverage", hovertemplate="coverage <b>%{customdata:.0f}%</b><extra></extra>"))
                fig.add_hline(y=0.8 * qh["band_width"].max(), line=dict(color=T.BLUE, dash="dot", width=1),
                              annotation_text="80 % coverage", annotation_font=dict(size=12, color=T.TEXT_2))
                fig.update_xaxes(title="hour (local)", dtick=3)
                fig.update_yaxes(title="band width (EUR/MWh) · coverage scaled")
                T.chart(fig, 380, legend=False)
        if qc is not None:
            raw_cv, raw_ho = qc[(qc.variant == "raw quantile band")].set_index("split")["coverage"].reindex(["cv", "holdout"])
            cal_cv, cal_ho = qc[qc.chosen].set_index("split")["coverage"].reindex(["cv", "holdout"])
            T.takeaway(f"The raw band covered only <b>{100 * raw_cv:.0f}%</b> of outcomes in CV. Conformal recalibration (widening each side by its recent "
                       f"out-of-sample misses) lifts CV coverage to <b>{100 * cal_cv:.0f}%</b>. On the holdout it rises from {100 * raw_ho:.0f}% to "
                       f"<b>{100 * cal_ho:.0f}%</b> but still falls short: the October-2026 surge put about a quarter of outcomes above the band, "
                       "so a calibration built from calmer months cannot fully catch a regime shift. Shorter windows adapt faster at the cost of "
                       "stability.", "warning")
        else:
            T.takeaway(f"The 10–90 % band covers only <b>{100 * q.loc['cv', 'coverage_10_90']:.0f}%</b> of outcomes in CV and "
                       f"<b>{100 * q.loc['holdout', 'coverage_10_90']:.0f}%</b> on the holdout (target 80 %).", "warning")

    # --- is "80 %" 80 % in every slice? (src/experiments/band_experiment.py) --------------------------------------------------------------
    bd = T.load_csv("band_coverage_breakdown.csv")
    if bd is not None and len(bd):
        T.section("Does 80 % mean 80 % everywhere?", anchor="calibration-slices",
                  subtitle="Coverage of the production band (adaptive conformal) by weekday and season · walk-forward CV and holdout")
        _dims = [("weekday", "By weekday", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]),
                 ("season", "By season", ["Winter", "Spring", "Summer", "Autumn"])]
        cols = st.columns(2)
        for col, (dim, title, order) in zip(cols, _dims):
            with col, T.card(title, "Share of hours inside the 10–90 % band · dashed line = 80 % target",
                             T.legend_html([("Walk-forward CV", T.BLUE), ("Holdout", T.ACCENT)], "box")):
                fig = go.Figure()
                for split, c_, nm in (("cv", T.BLUE, "CV"), ("holdout", T.ACCENT, "holdout")):
                    g = bd[(bd.dimension == dim) & (bd.split == split)].set_index("group").reindex(order).dropna(subset=["coverage"])
                    fig.add_trace(go.Bar(x=[tr(x) for x in g.index], y=100 * g["coverage"], name=nm, marker=dict(color=c_, cornerradius=4),
                                         customdata=np.column_stack([g["width"], g["n_hours"]]),
                                         hovertemplate="%{x}: <b>%{y:.0f}%</b> inside · width €%{customdata[0]:.0f} · %{customdata[1]:.0f} h<extra>" + nm + "</extra>"))
                fig.add_hline(y=80, line=dict(color=T.TEXT_2, dash="dash", width=1))
                fig.update_layout(barmode="group", hovermode="closest")
                fig.update_yaxes(title="% inside the band", range=[50, 100])
                fig.update_xaxes(showspikes=False)
                T.chart(fig, 300, legend=False)
        cvw = bd[(bd.split == "cv") & (bd.dimension != "hour")]
        lo_, hi_ = cvw.loc[cvw.coverage.idxmin()], cvw.loc[cvw.coverage.idxmax()]
        T.takeaway(f"On the CV months every weekday and season stays between <b>{100 * lo_.coverage:.0f}%</b> ({tr(lo_.group)}) and "
                   f"<b>{100 * hi_.coverage:.0f}%</b> ({tr(hi_.group)}), so the 80 % holds in each slice, not only on average. "
                   "The holdout months are shown for information only.", "insight")
    be, bc_ = T.load_csv("band_experiment.csv"), T.load_json("band_experiment_choice.json")
    if be is not None and bc_ is not None:
        T.section("Experiment: a band from the ensemble's disagreement", anchor="band-experiment",
                  subtitle="Five bands through the same adaptive update; the rule was written before the first run and uses the CV months only")
        _vl = {"production": "Production: quantile band", "centred": "Quantile shape on the ensemble", "spread": "Ensemble spread only",
               "production/spread": "Production, scaled by spread", "centred/spread": "Centred, scaled by spread"}
        tb = be.pivot(index="variant", columns="split", values=["coverage", "worst_30d", "width"])
        out = pd.DataFrame({"CV coverage": tb[("coverage", "cv")], "CV worst 30 days": tb[("worst_30d", "cv")], "CV width (€)": tb[("width", "cv")],
                            "Holdout coverage": tb[("coverage", "holdout")]}).reindex(list(_vl))
        out.index = [tr(_vl[i]) for i in out.index]
        out.index.name = tr("Band")
        T.table(out, fmt={"CV coverage": "{:.1%}", "CV worst 30 days": "{:.1%}", "CV width (€)": "{:.1f}", "Holdout coverage": "{:.1%}"},
                highlight=tr(_vl.get(bc_["band"], "")))
        if bc_["band"] == "production":
            T.takeaway("<b>No new band adopted.</b> Every variant already reaches about 80 % on the CV months, and none improves the worst 30-day "
                       "coverage by a full point, which the rule required. Member disagreement carries little information the quantile band "
                       "does not already have: the four models tend to miss together. The live shortfall comes from a regime shift that all "
                       "models missed at once, which is what the adaptive update is for.", "insight")
        else:
            T.takeaway(f"<b>Adopted:</b> {tr(_vl.get(bc_['band'], bc_['band']))}, by the rule fixed before the run.", "action")
    br, brc = T.load_csv("band_retest.csv"), T.load_json("band_retest_choice.json")
    if br is not None and brc is not None:
        T.section("Re-test: the band after the live alarm", anchor="band-retest",
                  subtitle="Triggered on 2 December 2026, when the live band covered 62 % of hours; same rule as above, decided on the CV months only")
        T.takeaway("<b>What went wrong live:</b> the adaptive band carried its state over from the August–October surge, when prices kept "
                   "landing above it, so by 17 November its lower edge sat too high. When prices fell in November, 27 % of hours landed below "
                   "the band, and with the old step size it recovered by only about one point a day.", "insight")
        _rl = {"production": "Production (step 0.05)", "gamma 0.10": "Step 0.10", "gamma 0.20": "Step 0.20", "window 90": "90-day memory",
               "bounded": "Miss rate kept in 2–20 %", "level": "Scaled by price level", "level+bounded": "Scaled and kept in 2–20 %"}
        tb = br.pivot(index="variant", columns="split", values=["coverage", "worst_30d", "width"])
        out = pd.DataFrame({"CV coverage": tb[("coverage", "cv")], "CV worst 30 days": tb[("worst_30d", "cv")], "CV width (€)": tb[("width", "cv")],
                            "Holdout coverage": tb[("coverage", "holdout")],
                            "Live coverage": tb[("coverage", "live")] if ("coverage", "live") in tb else np.nan}).reindex(list(_rl))
        out.index = [tr(_rl[i]) for i in out.index]
        out.index.name = tr("Band")
        T.table(out, fmt={"CV coverage": "{:.1%}", "CV worst 30 days": "{:.1%}", "CV width (€)": "{:.1f}", "Holdout coverage": "{:.1%}",
                          "Live coverage": "{:.1%}"}, highlight=tr(_rl.get(brc["band"], "")))
        _w = br[(br.split == "cv")].set_index("variant")
        if brc["band"] != "production":
            _c, _pr = _w.loc[brc["band"]], _w.loc["production"]
            _lv = br[br.split == "live"].set_index("variant")["coverage"]
            _nm = _rl[brc["band"]]                                # translated after the sentence (tr skips text with Cyrillic)
            T.takeaway(tr(f"<b>Adopted: {_nm}.</b> On the CV months its worst 30 days hold {100 * _c.worst_30d:.1f}% "
                       f"(production {100 * _pr.worst_30d:.1f}%) at {100 * (_c.width / _pr.width - 1):+.1f}% width. "
                       f"Replayed on the {brc['live_days']} live days it would have covered {100 * _lv.get(brc['band'], np.nan):.0f}% "
                       f"(production {100 * _lv.get('production', np.nan):.0f}%): no band setting reaches 80 % there, because the "
                       "misses came from the forecast's level, not from the band's width.").replace(_nm, tr(_nm)), "action")
        else:
            T.takeaway("<b>No change.</b> No variant passed the rule on the CV months.", "insight")
    le, lec = T.load_csv("level_experiment.csv"), T.load_json("level_choice.json")
    if le is not None and lec is not None:
        T.section("Re-test: correcting the forecast's daily level", anchor="level-retest",
                  subtitle="The live misses came from the daily price level, not the within-day shape; seven corrections, rule fixed before the run, CV months only")
        _ll = {"production": "Production (no correction)", "bias 7d": "Remove last 7 days' bias", "bias 7d half": "Remove half of last 7 days' bias",
               "bias 3d half": "Remove half of last 3 days' bias", "anchor 25 %": "Pull level 25 % toward yesterday",
               "anchor 50 %": "Pull level 50 % toward yesterday", "split weights": "Level from models with the best recent level"}
        tb = le.pivot(index="variant", columns="split", values=["mae", "level_mae", "dm_p"])
        out = pd.DataFrame({"CV MAE (€)": tb[("mae", "cv")], "CV level error (€)": tb[("level_mae", "cv")], "CV p-value": tb[("dm_p", "cv")],
                            "Holdout MAE (€)": tb[("mae", "holdout")],
                            "Live MAE (€)": tb[("mae", "live")] if ("mae", "live") in tb else np.nan}).reindex(list(_ll))
        out.index = [tr(_ll[i]) for i in out.index]
        out.index.name = tr("Correction")
        T.table(out, fmt={"CV MAE (€)": "{:.2f}", "CV level error (€)": "{:.2f}", "CV p-value": "{:.3f}", "Holdout MAE (€)": "{:.2f}",
                          "Live MAE (€)": "{:.1f}"}, highlight=tr(_ll.get(lec["level_correction"], "")))
        _cv = le[le.split == "cv"].set_index("variant")
        _lvm = le[le.split == "live"].set_index("variant")["gain_vs_production"]
        if lec["level_correction"] == "production":
            _worse = -_cv.drop(index=["production", "split weights"], errors="ignore")["gain_vs_production"]
            T.takeaway(tr(f"<b>No correction adopted.</b> On the CV months every bias and anchor correction made the forecast worse, by "
                          f"€{_worse.min():.1f} to €{_worse.max():.1f}/MWh: in the back-test a day's level error carried over little to the "
                          f"next days, so correcting for it added noise. Taking the level from the models with the best recent level tied "
                          f"with production (difference €{abs(_cv.loc['split weights', 'gain_vs_production']):.2f}/MWh). On the "
                          f"{lec['live_days']} live days that variant would have been €{_lvm.get('split weights', np.nan):.1f}/MWh better, "
                          "but live results are reported only, so it is not adopted. It is the first candidate if the live gap persists."), "insight")
        else:
            _nm = _ll[lec["level_correction"]]
            T.takeaway(tr(f"<b>Adopted: {_nm}</b>, by the rule fixed before the run.").replace(_nm, tr(_nm)), "action")
    se, sec = T.load_csv("surge_experiment.csv"), T.load_json("surge_choice.json")
    if se is not None and sec is not None:
        T.section("Test: new signals for price surges", anchor="surge-test",
                  subtitle="Regional tightness, generation mix and hydro storage added to LightGBM; rules registered and committed before the run, CV months only")
        _sl = {"base": "Production features", "stress": "+ regional tightness (7)", "genmix": "+ generation mix two days back (8)",
               "hydro": "+ hydro storage (2)", "all": "+ all three"}
        _w = {"cv": "CV Jul 2024 - Jul 2026", "oct": "Surge Oct 2026", "nov": "Nov 2026"}
        _p = se.pivot(index="variant", columns="window", values=["mae", "spike_mae", "dm_p"])
        out = pd.DataFrame({"CV MAE (€)": _p[("mae", _w["cv"])], "CV spike error (€)": _p[("spike_mae", _w["cv"])],
                            "CV p-value": _p[("dm_p", _w["cv"])], "Oct 2026 MAE (€)": _p[("mae", _w["oct"])],
                            "Nov 2026 MAE (€)": _p[("mae", _w["nov"])]}).reindex(list(_sl))
        out.index = [tr(_sl[i]) for i in out.index]
        out.index.name = tr("Variant")
        T.table(out, fmt={"CV MAE (€)": "{:.2f}", "CV spike error (€)": "{:.1f}", "CV p-value": "{:.3f}",
                          "Oct 2026 MAE (€)": "{:.1f}", "Nov 2026 MAE (€)": "{:.1f}"},
                highlight=tr(_sl.get(sec["winner"] or "base", "")))
        _cv = se[se.window == _w["cv"]].set_index("variant")
        _oct = se[se.window == _w["oct"]].set_index("variant")
        if not sec["winner"]:
            _best = _cv.drop(index="base")["mae"].idxmin()
            _bn = _sl[_best]
            T.takeaway(tr(f"<b>No new signal adopted.</b> The best variant, {_bn}, was €{-_cv.loc[_best, 'delta_vs_base']:.2f}/MWh "
                          f"better on the CV months, but the difference is not significant (p = {_cv.loc[_best, 'dm_p']:.2f}). None of the "
                          f"variants lowered the error on the most expensive hours by more than €{(_cv.loc['base', 'spike_mae'] - _cv['spike_mae'].min()):.1f}/MWh, "
                          f"and in the October surge the production features still ran €{-_oct.loc['base', 'bias']:.0f}/MWh too low on average. "
                          "Surges are not explained by these inputs; the next step is a band whose upper side reaches them.").replace(_bn, tr(_bn)), "insight")
        else:
            _nm = _sl[sec["winner"]]
            T.takeaway(tr(f"<b>Stage 1 passed: {_nm}.</b> It goes to stage 2, a test inside the full ensemble, before production changes.").replace(_nm, tr(_nm)), "action")

    bt, btc = T.load_csv("band_tail.csv"), T.load_json("band_tail_choice.json")
    if bt is not None and btc is not None:
        T.section("Test: a band that follows volatility and reaches surges", anchor="band-tail",
                  subtitle="Width scaled by recent volatility or recent error, upper edge anchored at the highest member; rules registered before the run, CV months only")
        _tl = {"production": "Production (step 0.10)", "vol": "Scaled by 7-day price volatility", "err": "Scaled by 7-day forecast error",
               "upper": "Upper edge at the highest member", "upper+err": "Upper edge + error scaling"}
        tb = bt.pivot(index="variant", columns="split", values=["coverage", "worst_30d", "width", "spike_coverage"])
        out = pd.DataFrame({"CV coverage": tb[("coverage", "cv")], "CV worst 30 days": tb[("worst_30d", "cv")], "CV width (€)": tb[("width", "cv")],
                            "CV spike-hour coverage": tb[("spike_coverage", "cv")], "Holdout coverage": tb[("coverage", "holdout")],
                            "Live coverage": tb[("coverage", "live")] if ("coverage", "live") in tb else np.nan}).reindex(list(_tl))
        out.index = [tr(_tl[i]) for i in out.index]
        out.index.name = tr("Band")
        T.table(out, fmt={"CV coverage": "{:.1%}", "CV worst 30 days": "{:.1%}", "CV width (€)": "{:.1f}", "CV spike-hour coverage": "{:.1%}",
                          "Holdout coverage": "{:.1%}", "Live coverage": "{:.1%}"}, highlight=tr(_tl.get(btc["band"], "")))
        _cv = bt[bt.split == "cv"].set_index("variant")
        _lv = bt[bt.split == "live"].set_index("variant")
        if btc["band"] == "production":
            T.takeaway(tr(f"<b>No change.</b> No variant passed the rule on the CV months. Scaling by volatility or recent error made the band "
                          f"{100 * (_cv.loc['err', 'width'] / _cv.loc['production', 'width'] - 1):.0f}% wider without a better worst month, and "
                          f"the highest-member anchor barely moved it. On the most expensive 5 % of CV hours every variant held only "
                          f"{100 * _cv['spike_coverage'].min():.0f}–{100 * _cv['spike_coverage'].max():.0f}% of prices. On the {btc['live_days']} live days "
                          f"none of the most expensive hours fell inside the band ({100 * (_lv['spike_coverage'].max() if len(_lv) else np.nan):.0f}%): the forecast's level "
                          "is too low on those days, and no band rule built from past errors fixes that."), "insight")
        else:
            _nm = _tl[btc["band"]]
            T.takeaway(tr(f"<b>Adopted: {_nm}</b>, by the rule fixed before the run.").replace(_nm, tr(_nm)), "action")

    st_, stc = T.load_csv("surge_training_experiment.csv"), T.load_json("surge_training_choice.json")
    if st_ is not None and stc is not None:
        T.section("Test: training aimed at surges", anchor="surge-training",
                  subtitle="Recent rows weighted more, and a two-step model for surge hours; rule registered and committed before the run, CV months only")
        _sv = {"base": "Production LightGBM", "rw180": "Recent rows weighted more (half-life 180 days)",
               "rw365": "Recent rows weighted more (half-life 365 days)", "rw730": "Recent rows weighted more (half-life 730 days)",
               "mix": "Two-step: surge model blended in by surge probability"}
        _w = {"cv": "CV Jul 2024 - Jul 2026", "oct": "Surge Oct 2026", "nov": "Nov 2026"}
        _p = st_.pivot(index="variant", columns="window", values=["mae", "surge_mae", "surge_dm_p"])
        out = pd.DataFrame({"CV MAE (€)": _p[("mae", _w["cv"])], "CV surge-hour error (€)": _p[("surge_mae", _w["cv"])],
                            "Surge-hour p-value": _p[("surge_dm_p", _w["cv"])],
                            "Oct 2026 surge-hour error (€)": _p[("surge_mae", _w["oct"])],
                            "Nov 2026 MAE (€)": _p[("mae", _w["nov"])]}).reindex(list(_sv))
        out.index = [tr(_sv[i]) for i in out.index]
        out.index.name = tr("Variant")
        T.table(out, fmt={"CV MAE (€)": "{:.2f}", "CV surge-hour error (€)": "{:.1f}", "Surge-hour p-value": "{:.3f}",
                          "Oct 2026 surge-hour error (€)": "{:.1f}", "Nov 2026 MAE (€)": "{:.1f}"},
                highlight=tr(_sv.get(stc["winner"] or "base", "")))
        _cv = st_[st_.window == _w["cv"]].set_index("variant")
        _oc = st_[st_.window == _w["oct"]].set_index("variant")
        if not stc["winner"]:
            T.takeaway(tr(f"<b>No change.</b> Weighting recent rows more made the most expensive hours worse, not better (half-life 180 "
                          f"days: €{_cv.loc['rw180', 'delta_surge_mae']:.1f}/MWh worse, p = {_cv.loc['rw180', 'surge_dm_p']:.3f}). The two-step "
                          f"model lowered the surge-hour error by €{-_cv.loc['mix', 'delta_surge_mae']:.1f}/MWh, but not significantly "
                          f"(p = {_cv.loc['mix', 'surge_dm_p']:.2f}), and it cost €{_cv.loc['mix', 'delta_mae']:.2f}/MWh on all hours, more than "
                          "the €0.10 the rule allows: it lifts the forecast whenever a surge looks possible, and most of those hours stay "
                          f"ordinary. In the October surge it was €{-_oc.loc['mix', 'delta_surge_mae']:.1f}/MWh better on the most expensive "
                          "hours (reported only)."), "insight")
        else:
            _nm = _sv[stc["winner"]]
            T.takeaway(tr(f"<b>Stage 1 passed: {_nm}.</b> It goes to stage 2, a test inside the full ensemble, before production changes.").replace(_nm, tr(_nm)), "action")
        ssc = T.load_csv("surge_scenario_check.csv")
        if ssc is not None and {_w["cv"], "Holdout Aug - Oct 2026", "Nov 2026"} <= set(ssc.window):
            _s = ssc.set_index("window")
            with T.card("Why no “if it spikes” price is shown",
                        "The two-step model's surge price on hours with spike probability 10 % or more · checked after the experiment, for display only"):
                t = pd.DataFrame({"Flagged hours": _s["flagged_hours"], "Share that spiked": _s["surge_rate_flagged"],
                                  "Surge price error when it spiked (€)": _s["s_err_surged"],
                                  "Forecast error when it spiked (€)": _s["base_err_surged"],
                                  "Surge price too high when it did not (€)": _s["s_bias_quiet"]})
                t.index = [tr(i) for i in t.index]
                t.index.name = tr("Window")
                T.table(t, fmt={"Flagged hours": "{:,.0f}", "Share that spiked": "{:.0%}", "Surge price error when it spiked (€)": "{:.1f}",
                                "Forecast error when it spiked (€)": "{:.1f}", "Surge price too high when it did not (€)": "{:.1f}"})
            _c, _h, _n = _s.loc[_w["cv"]], _s.loc["Holdout Aug - Oct 2026"], _s.loc["Nov 2026"]
            T.takeaway(tr(f"<b>Not shown.</b> On CV hours flagged at 10 % or more that did spike, the surge price was €{_c.s_err_surged:.1f} off "
                          f"against €{_c.base_err_surged:.1f} for the forecast: barely better. On flagged hours that stayed ordinary it was "
                          f"€{_c.s_bias_quiet:.1f} too high. In August to October and in November it was worse than the forecast even on the hours "
                          f"that spiked (€{_h.s_err_surged:.1f} vs €{_h.base_err_surged:.1f}; €{_n.s_err_surged:.1f} vs €{_n.base_err_surged:.1f}, "
                          "reported only). A second price that is often far too high would invite wrong trades, so the spike probability stays "
                          "the signal."), "insight")

    sr, scc = T.load_csv("spike_reliability.csv"), T.load_json("spike_calibration_choice.json")
    if sr is not None and scc is not None:
        T.section("Test: is the spike probability a probability?", anchor="spike-calibration",
                  subtitle="Hours grouped by the probability the model gave them, against how often a spike really followed; CV months, rule registered before the run")
        _rp = sr.pivot(index="band", columns="candidate", values=["hours", "mean_predicted", "observed_rate"]).reindex(sr["band"].unique())
        out = pd.DataFrame({"Hours (before)": _rp[("hours", "balanced")], "Said (before)": _rp[("mean_predicted", "balanced")],
                            "Happened (before)": _rp[("observed_rate", "balanced")], "Hours (now)": _rp[("hours", "plain")],
                            "Said (now)": _rp[("mean_predicted", "plain")], "Happened (now)": _rp[("observed_rate", "plain")]})
        out.index.name = tr("Probability band")
        T.table(out, fmt={"Hours (before)": "{:,.0f}", "Said (before)": "{:.0%}", "Happened (before)": "{:.0%}",
                          "Hours (now)": "{:,.0f}", "Said (now)": "{:.0%}", "Happened (now)": "{:.0%}"})
        _cvs = scc["cv"]
        if scc.get("adopted"):
            _top = sr[(sr.candidate == "balanced") & (sr.band == "50%+")]
            T.takeaway(tr(f"<b>Adopted: the classifier without class weights.</b> The old model weighted spike hours 19 times more, "
                          f"which helps ranking but inflates the number: hours it put above 50 % (on average {_top['mean_predicted'].iloc[0]:.0%}) "
                          f"saw a spike only {_top['observed_rate'].iloc[0]:.0%} of the time. Without the weights the Brier score fell from "
                          f"{_cvs['balanced']['brier']:.4f} to {_cvs['plain']['brier']:.4f} (p < 0.001) and the ranking stayed as good "
                          f"(AUC {_cvs['plain']['auc']:.3f}). Risk levels on every page now use one scale: low below 10 %, medium 10–30 %, high 30 % and above."), "action")
        else:
            T.takeaway(tr("<b>No change.</b> No candidate beat the current classifier by the rule fixed before the run."), "insight")

    T.section("Shadow forecasts on live days", anchor="shadow",
              subtitle="Two near-misses run next to production every day, unpublished, and are judged once at 60 counted days by a rule registered before the first shadow day")
    shs = T.load_json("shadow_summary.json")
    _names = {"mix": "Two-step surge blend vs production", "gas_lgbm": "LightGBM with gas flows vs production LightGBM"}
    if shs is None:
        T.takeaway(tr("<b>Starting.</b> The first shadow forecasts are made by the next daily run; results appear here once their delivery days have published prices."), "insight")
    else:
        n, need = int(shs.get("counted_days", 0)), int(shs.get("decision_days", 60))
        rows = []
        for k, lbl in _names.items():
            v = shs.get(k)
            if not v:
                continue
            rows.append({"Comparison": tr(lbl), "MAE (€)": v["mae"], "Reference MAE (€)": v["mae_ref"], "Surge-hour error (€)": v["surge_mae"],
                         "Reference surge-hour error (€)": v["surge_mae_ref"], "Status": tr(v["outcome"])})
        if rows:
            T.table(pd.DataFrame(rows).set_index("Comparison"),
                    fmt={"MAE (€)": "{:.1f}", "Reference MAE (€)": "{:.1f}", "Surge-hour error (€)": "{:.1f}", "Reference surge-hour error (€)": "{:.1f}"})
        if shs.get("final"):
            T.takeaway(tr(f"<b>Decision reached</b> on {n} counted days ({shs['first_day']} to {shs['last_day']}). See the status column."), "action")
        else:
            T.takeaway(tr(f"<b>Collecting: {n} of {need} counted days</b> (logging since {shs.get('logging_since', '—')}). Running numbers do not move "
                          "the decision date; with few days, one surge can swing them either way."), "insight")

# ================================================================== classifier
with tab4:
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
                fig.add_trace(go.Scatter(x=[b.threshold], y=[b.cost], mode="markers+text", text=[f"  optimum {b.threshold:.2f}"],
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

# ================================================================== monitoring
with tab5:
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

# ================================================================== history: model versions and every decision
with tab6:
    T.section("Model versions in production", anchor="versions",
              subtitle="Every live forecast records the date its model was trained until; scores come from the live track record")
    fl, trk = T.load_csv("forecast_log.csv"), T.load_csv("live_track_record.csv")
    if fl is not None and "model_trained_until" in fl and fl["model_trained_until"].notna().any():
        f = fl[fl["is_live"].astype(str).str.lower() == "true"].dropna(subset=["model_trained_until"])
        v = f.groupby("model_trained_until").agg(first_day=("delivery_day", "min"), last_day=("delivery_day", "max"),
                                                 days=("delivery_day", "nunique")).sort_index(ascending=False)
        if trk is not None and len(trk):
            tk = trk.assign(delivery_day=trk["delivery_day"].astype(str))
            dd = f.drop_duplicates("delivery_day").set_index("delivery_day")["model_trained_until"]
            tk["version"] = tk["delivery_day"].map(dd)
            tk = tk.dropna(subset=["version"])
            sc = pd.DataFrame({"live MAE": tk.groupby("version").apply(lambda g: np.average(g["mae_model"], weights=g["hours"]), include_groups=False),
                               "naive MAE": tk.groupby("version").apply(lambda g: np.average(g["mae_naive"], weights=g["hours"]), include_groups=False),
                               "days scored": tk.groupby("version").size()})
            v = v.join(sc)
        v = v.rename(columns={"first_day": "First forecast", "last_day": "Last forecast", "days": "Live days"})
        v.index.name = tr("Trained until")
        T.table(v, fmt={"live MAE": "€{:.1f}", "naive MAE": "€{:.1f}", "days scored": "{:.0f}", "Live days": "{:.0f}"}, highlight=str(v.index[0]))
        st.caption("The model is retrained every Monday on all data up to that point. Forecast logs are committed by the daily job before the "
                   "auction closes, so the git history shows when each forecast existed.")
    else:
        T.missing("Model version log")
    sc = T.load_csv("scorecard.csv")
    if sc is not None and len(sc):
        T.section("Scorecard: the same windows for every model and version", anchor="scorecard",
                  subtitle="Spike error = error on the most expensive 5 % of hours of each window; skill compares with \"same hour yesterday\" on the same hours")
        _sc = sc.copy()
        _sc["window"] = _sc["window"].map(lambda w: tr("Live, model trained to {}").replace("{}", w.rsplit(" ", 1)[-1])
                                          if w.startswith("Live, model trained to ") else tr(w))
        _sc["model"] = _sc["model"].map(tr)
        out = _sc.rename(columns={"window": "Window", "model": "Model", "days": "Days", "mae": "MAE (€)", "rmse": "RMSE (€)",
                                  "bias": "Bias (€)", "spike_mae": "Spike error (€)", "skill": "Skill", "spike_skill": "Spike skill"})
        out = out[["Window", "Model", "Days", "MAE (€)", "RMSE (€)", "Bias (€)", "Spike error (€)", "Skill", "Spike skill"]].set_index("Window")
        out.index.name = tr("Window")
        T.table(out, fmt={"Days": "{:.0f}", "MAE (€)": "{:.1f}", "RMSE (€)": "{:.1f}", "Bias (€)": "{:+.1f}", "Spike error (€)": "{:.1f}",
                          "Skill": "{:+.0%}", "Spike skill": "{:+.0%}"})
        _cv = sc[(sc.source == "backtest") & sc.window.str.startswith("CV") & (sc.model == "Production ensemble")]
        _lv = sc[(sc.source == "live") & (sc.window == "All live days")]
        if len(_cv) and len(_lv):
            _c, _l = _cv.iloc[0], _lv.iloc[0]
            T.takeaway(tr(f"<b>The spike hours are where the live model falls short.</b> In the back-test the ensemble beat naive by "
                          f"{100 * _c.skill:.0f}% overall and by {100 * _c.spike_skill:.0f}% on the most expensive 5 % of hours. Over "
                          f"{int(_l.days)} live days it is {100 * _l.skill:+.0f}% overall and {100 * _l.spike_skill:+.0f}% on those hours "
                          f"(error €{_l.spike_mae:.0f}/MWh). Better surge handling is the next target, judged on this table."), "insight")
    T.section("Every decision and the rule behind it", anchor="decisions",
              subtitle="Each experiment fixed its rule before the result was seen; rejected ideas stay listed")
    _dec = [("phase1_choice.json", "Point forecast", lambda j: "adopted: ensemble of four models" if j.get("point_forecast") == "ada4" else f"adopted: {j['point_forecast']}", "rule"),
            ("phase1_choice.json", "Uncertainty band", lambda j: "adopted: adaptive conformal band", "band_rule"),
            ("band_experiment_choice.json", "Band from ensemble spread", lambda j: "rejected" if j["band"] == "production" else f"adopted: {j['band']}", "rule"),
            ("feature_choice.json", "Interconnector capacity", lambda j: "adopted" if j.get("use_capacity") else "rejected", "rule"),
            ("feature_choice.json", "Fuel and carbon prices", lambda j: "adopted" if j.get("use_fuels") else "rejected", "rule"),
            ("regional_choice.json", "Regional features (RO, GR, HU, DE)", lambda j: "adopted" if j.get("adopt") else "rejected", "rule"),
            ("robust_choice.json", "Robust variants for price jumps", lambda j: "rejected" if j.get("variant") == "lightgbm" else f"adopted: {j['variant']}", "rule"),
            ("model_choice.json", "Level-adjusted final model", lambda j: "adopted" if j.get("level_adjusted_final_model") else "rejected", "rule"),
            ("quarter_choice.json", "15-minute shape model", lambda j: "adopted", "rule"),
            ("battery_quarter_choice.json", "Battery on 15-minute schedule", lambda j: "adopted" if j.get("schedule_on") == "quarter" else "rejected", "rule"),
            ("battery_uncertainty_choice.json", "Battery schedule using the band", lambda j: "rejected" if j.get("schedule_on") == "forecast" else "adopted", "rule"),
            ("band_retest_choice.json", "Band re-test after the live alarm", lambda j: "no change" if j["band"] == "production" else f"adopted: {j['band']}", "rule"),
            ("gap_choice.json", "Fill missing recent prices by persistence", lambda j: "adopted" if j.get("choice") == "persist" else "rejected", "rule"),
            ("level_choice.json", "Daily level correction after the live slump", lambda j: "rejected" if j["level_correction"] == "production" else f"adopted: {j['level_correction']}", "rule"),
            ("surge_choice.json", "Surge signals (regional tightness, generation mix, hydro)", lambda j: "rejected" if not j.get("winner") else f"stage 1 passed: {j['winner']}", "rule"),
            ("band_tail_choice.json", "Band scaled by volatility, upper-tail anchor", lambda j: "rejected" if j["band"] == "production" else f"adopted: {j['band']}", "rule"),
            ("surge_training_choice.json", "Training aimed at surges (recency, two-step model)", lambda j: "rejected" if not j.get("winner") else f"stage 1 passed: {j['winner']}", "rule"),
            ("gas_choice.json", "Gas flows from ENTSOG (demand, storage)", lambda j: f"stage 1 passed ({'surge' if j.get('surge_rule') else 'point'} rule)" if j.get("passed") else "rejected", "rule"),
            ("spike_calibration_choice.json", "Spike probability without class weights", lambda j: "adopted" if j.get("adopted") else "rejected", "rule")]
    rows = []
    for fn, name, res, rule_key in _dec:
        j = T.load_json(fn)
        if j is None:
            continue
        try:
            outcome = res(j)
        except Exception:
            outcome = "—"
        rows.append({"Decision": name, "Outcome": outcome, "Rule": j.get(rule_key) or "—"})
    if rows:
        d = pd.DataFrame(rows).set_index("Decision")
        d.index = [tr(i) for i in d.index]
        d.index.name = tr("Decision")
        T.table(d, badges={"Outcome": lambda x: (tr(x), "good" if str(x).startswith("adopted") else "neutral")})

T.next_steps([("views/3_Forecast.py", "Forecast", "The chosen model in the back-test and live."),
              ("views/6_Battery.py", "Battery simulation", "What forecast skill is worth in money."),
              ("views/7_About.py", "About and method", "Data, cleaning and limitations.")])
