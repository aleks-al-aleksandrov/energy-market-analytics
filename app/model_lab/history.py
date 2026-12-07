"""Model Lab tab: History."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import theme as T
from i18n import tr


def render() -> None:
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
            ("spike_calibration_choice.json", "Spike probability without class weights", lambda j: "adopted" if j.get("adopted") else "rejected", "rule"),
            ("surge_recal_choice.json", "Recalibrating the top of the forecast", lambda j: "rejected" if not j.get("winner") else f"stage 1 passed: {j['winner']}", "rule"),
            ("band_recentre_choice.json", "Band centred on the forecast", lambda j: "rejected" if j["band"] == "production" else "adopted: band moved by forecast minus median", "rule")]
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
