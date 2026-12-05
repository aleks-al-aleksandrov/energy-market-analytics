"""Model Lab tab: Probabilistic."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import theme as T
from i18n import tr


def render() -> None:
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
