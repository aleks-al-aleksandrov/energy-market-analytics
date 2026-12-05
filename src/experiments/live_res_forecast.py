"""Live forecasts without tomorrow's wind/solar forecast: the cost, and three fixes.

Pre-registered in docs/experiments/2026-12-live-res-forecast.md (rule written before any result).

    python -m src.experiments.live_res_forecast                   # every candidate not cached yet, then the decision
    python -m src.experiments.live_res_forecast --candidate keep  # one candidate's walk-forward only (cached)
    python -m src.experiments.live_res_forecast --decide          # the decision from the cached predictions

Live, ENTSO-E's day-ahead wind and solar forecast for Bulgaria is published after gate closure, so the live pipeline sees
it missing and computes the residual load as the load itself. Scenarios of what a run sees for delivery day D:
    asis         everything (the back-test)
    live         a run at ~09:00 UTC: wind/solar for D missing, load for D missing in its last CET hour
    live_noload  a run before ~06:00 UTC: load for D missing as well
Candidates (full adaptive ensembles, every member retrained):
    keep    production                                    (baseline)
    no_ws   without wind/solar and the residual-load features; LEAR uses the load forecast instead
    lag_ws  wind/solar of the same hour of D-1 in place of D's
    wx_ws   wind/solar for D estimated from the Open-Meteo forecast already ingested (monthly refit, earlier months only)
RULE (fixed before running): on CV months 2024-07..2026-07 under `live`, a candidate replaces `keep` if its MAE is at least
EUR 0.10 lower and Diebold-Mariano p < 0.05 with it better; several pass -> lowest MAE. Holdout and November reported only.

Writes reports/live_res_forecast.csv (every window x candidate x scenario), reports/live_res_forecast_members.csv and
reports/live_res_forecast_choice.json. Hourly predictions are cached in data/processed/live_res_<candidate>.parquet.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd

from src import config as C
from src.features import TARGET, build_features, feature_columns

log = logging.getLogger("live_res")
CV = pd.period_range("2024-07", "2026-07", freq="M")
REPORT = {"Holdout Aug - Oct 2026": pd.period_range("2026-08", "2026-10", freq="M"),
          "Nov 2026": pd.period_range("2026-11", "2026-11", freq="M")}
CV_NAME = "CV Jul 2024 - Jul 2026"
MIN_GAIN, ALPHA = 0.10, 0.05
REFIT_DAYS = 7
BASELINE = "keep"
CANDIDATES = ["no_ws", "lag_ws", "wx_ws"]
SCENARIOS = ["asis", "live", "live_noload"]
DECIDE_SCENARIO = "live"
MEMBERS = ["lightgbm", "ridge", "level", "lear"]
RES_FEATURES = ["wind_forecast", "solar_forecast", "residual_load_forecast", "res_load_ratio", "res_load_d_mean",
                "res_load_d_ramp"]
WX_MIN_MONTHS = 6
WX_PARAMS = dict(n_estimators=300, num_leaves=31)


# ---------------------------------------------------------------------------------------------- inputs
def last_hour_mask(f: pd.DataFrame) -> pd.Series:
    """The last hour of each CET delivery day (00:00-01:00 Sofia on D+1): published with the next Sofia day."""
    g = f.groupby("delivery_day")
    return g.cumcount() == g["delivery_day"].transform("size") - 1


def with_inputs(f: pd.DataFrame, load: pd.Series, wind: pd.Series, solar: pd.Series) -> pd.DataFrame:
    """f with the system forecasts replaced and every derived feature recomputed exactly as clean.py / features.py do."""
    g = f.copy()
    g["load_forecast"], g["wind_forecast"], g["solar_forecast"] = load, wind, solar
    g["residual_load_forecast"] = load - wind.fillna(0) - solar.fillna(0)          # clean.build_hourly
    g["res_load_ratio"] = g["residual_load_forecast"] / g["load_forecast"]
    g["res_load_d_mean"] = g.groupby("delivery_day")["residual_load_forecast"].transform("mean")
    g["res_load_d_ramp"] = g["residual_load_forecast"] - g["res_load_d_mean"]
    return g


def wx_estimate(f: pd.DataFrame, series: str) -> pd.Series:
    """`series` (wind_forecast / solar_forecast) estimated from the D-1 Open-Meteo forecast: one LightGBM per calendar month,
    trained on all earlier months; months with fewer than WX_MIN_MONTHS earlier months of data get no estimate."""
    from src.models import make_lgbm
    cols = [c for c in f.columns if c.startswith("wfc_")] + ["hour", "month"]
    month = pd.PeriodIndex(f["delivery_day"], freq="M")
    out = pd.Series(np.nan, index=f.index)
    have = f[series].notna()
    first = month[have].min()
    for m in sorted(set(month)):
        if (m - first).n < WX_MIN_MONTHS:
            continue
        tr = have & (month < m)
        model = make_lgbm(WX_PARAMS).fit(f.loc[tr, cols], f.loc[tr, series])
        te = month == m
        out[te] = np.clip(model.predict(f.loc[te, cols]), 0, float(f.loc[tr, series].max()))
    return out


def frames(f: pd.DataFrame, candidate: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """(training frame, {scenario: frame the test days are predicted from}) for one candidate."""
    load, wind, solar = f["load_forecast"], f["wind_forecast"], f["solar_forecast"]
    last = last_hour_mask(f)
    nan = pd.Series(np.nan, index=f.index)
    load_live = load.mask(last)
    if candidate in ("keep", "no_ws"):
        w, s = wind, solar
        w_live, s_live = nan, nan
    elif candidate == "lag_ws":
        w, s = wind.shift(24), solar.shift(24)        # same hour of D-1; its last CET hour is in Sofia day D: not out yet
        w_live, s_live = w.mask(last), s.mask(last)
    elif candidate == "wx_ws":
        w, s = wx_estimate(f, "wind_forecast"), wx_estimate(f, "solar_forecast")
        w_live, s_live = w, s                         # the weather forecast for D is out at every run
    else:
        raise ValueError(candidate)
    train = with_inputs(f, load, w, s)
    tests = {"asis": train,
             "live": with_inputs(f, load_live, w_live, s_live),
             "live_noload": with_inputs(f, nan, w_live, s_live)}
    if candidate == "no_ws":                          # LEAR's residual-load regressors become the load forecast
        train = train.assign(residual_load_forecast=load)
        tests = {"asis": train, "live": train.assign(residual_load_forecast=load_live),
                 "live_noload": train.assign(residual_load_forecast=nan)}
    return train, tests


def candidate_features(candidate: str) -> list[str]:
    feats = feature_columns()
    return [c for c in feats if c not in RES_FEATURES] if candidate == "no_ws" else feats


# ---------------------------------------------------------------------------------------------- walk-forward
def run_candidate(f: pd.DataFrame, candidate: str, params: dict | None, months: list[pd.Period]) -> pd.DataFrame:
    """Hourly member forecasts for every test day: trained on complete history, predicted under every scenario."""
    from src.ensemble import lear_forecast
    from src.models import LevelAdjusted, make_lgbm, make_ridge

    feats = candidate_features(candidate)
    train, tests = frames(f, candidate)
    makers = {"lightgbm": lambda: make_lgbm(params), "ridge": lambda: make_ridge(feats),
              "level": lambda: LevelAdjusted(make_lgbm(params))}
    valid = f[TARGET].notna()
    day = f["delivery_day"]
    in_scope = pd.PeriodIndex(day, freq="M").isin(months) & valid
    days = np.sort(day[in_scope].unique())
    out: dict[tuple[str, str], list[pd.Series]] = {(m, s): [] for m in makers for s in SCENARIOS}
    t0 = time.time()
    for i in range(0, len(days), REFIT_DAYS):
        block = days[i:i + REFIT_DAYS]
        tr = valid & (day < block[0])
        te = in_scope & day.isin(block)
        if tr.sum() < 180 * 24 or te.sum() == 0:
            continue
        for name, mk in makers.items():
            model = mk().fit(train.loc[tr, feats], train.loc[tr, TARGET])
            for s in SCENARIOS:
                out[(name, s)].append(pd.Series(model.predict(tests[s].loc[te, feats]), index=f.index[te]))
        if i // REFIT_DAYS % 10 == 0:
            log.info("%s: block %d/%d (%.0f min)", candidate, i // REFIT_DAYS + 1, -(-len(days) // REFIT_DAYS), (time.time() - t0) / 60)
    cols = {f"{m}|{s}": pd.concat(v) for (m, s), v in out.items()}
    lear_days = pd.DatetimeIndex(days)
    for s in SCENARIOS:
        res_today = None if s == "asis" else tests[s]["residual_load_forecast"]
        cols[f"lear|{s}"] = lear_forecast(train, lear_days, res_today=res_today)
        log.info("%s: LEAR %s done", candidate, s)
    p = pd.DataFrame(cols)
    p = p[valid.reindex(p.index).to_numpy()]
    p.insert(0, "actual", f.loc[p.index, TARGET])
    p.insert(0, "delivery_day", f.loc[p.index, "delivery_day"])
    return p


def ensemble(p: pd.DataFrame, scenario: str) -> pd.Series:
    """ada4: weights 1 / MAE^2 of each member over the previous 14 days, from the members' forecasts in the same scenario."""
    from src.experiments.phase1_experiment import adaptive_ensemble
    q = p[["delivery_day", "actual"]].copy()
    for m in MEMBERS:
        q[m] = p[f"{m}|{scenario}"]
    return adaptive_ensemble(q, MEMBERS).reindex(p.index)


# ---------------------------------------------------------------------------------------------- scoring
def passes(cv: pd.DataFrame) -> tuple[list[str], str]:
    """cv: rows per candidate (decision scenario) with mae, dm_stat, dm_p against keep. Returns (passing, choice)."""
    b = cv.loc[BASELINE, "mae"]
    ok = [c for c in CANDIDATES if c in cv.index and cv.loc[c, "mae"] <= b - MIN_GAIN
          and cv.loc[c, "dm_p"] < ALPHA and cv.loc[c, "dm_stat"] < 0]
    return ok, (min(ok, key=lambda c: cv.loc[c, "mae"]) if ok else BASELINE)


def score(preds: dict[str, pd.DataFrame], naive: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    from src.evaluate import diebold_mariano
    from src.surge import SURGE_Q
    ens = pd.DataFrame({(c, s): ensemble(p, s) for c, p in preds.items() for s in SCENARIOS})
    base = preds[BASELINE]
    common = ens.dropna().index.intersection(naive.dropna().index)
    ens = ens.loc[common]
    actual, dday = base.loc[common, "actual"], base.loc[common, "delivery_day"]
    month = pd.PeriodIndex(dday, freq="M")
    ref_live = ens[(BASELINE, DECIDE_SCENARIO)]
    ref_asis = ens[(BASELINE, "asis")]
    rows, mrows = [], []
    for win, months in {CV_NAME: CV, **REPORT}.items():
        w = month.isin(months)
        if not w.any():
            continue
        a, d = actual[w], dday[w]
        surge = a >= a.quantile(SURGE_Q)
        for (c, s) in ens.columns:
            e = a - ens.loc[w, (c, s)]
            r = dict(window=win, candidate=c, scenario=s, days=int(d.nunique()), hours=int(w.sum()),
                     mae=float(e.abs().mean()), bias=float(-e.mean()), surge_mae=float(e[surge].abs().mean()),
                     skill_vs_naive=float(1 - e.abs().mean() / (a - naive[common][w]).abs().mean()))
            for name, ref in (("vs_keep_live", ref_live), ("vs_keep_asis", ref_asis)):
                er = a - ref[w]
                same = np.allclose(e.to_numpy(), er.to_numpy())
                st, pv = (np.nan, np.nan) if same else diebold_mariano(e, er, d)
                r[f"delta_{name}"], r[f"dm_stat_{name}"], r[f"dm_p_{name}"] = float(e.abs().mean() - er.abs().mean()), st, pv
            rows.append(r)
        for c, p in preds.items():
            for m in MEMBERS:
                for s in SCENARIOS:
                    e = a - p.loc[common, f"{m}|{s}"][w]
                    mrows.append(dict(window=win, candidate=c, member=m, scenario=s, mae=float(e.abs().mean()),
                                      bias=float(-e.mean())))
    return pd.DataFrame(rows), pd.DataFrame(mrows)


# ---------------------------------------------------------------------------------------------- main
def _cache(candidate: str):
    return C.DATA_PROCESSED / f"live_res_{candidate}.parquet"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", choices=[BASELINE] + CANDIDATES)
    ap.add_argument("--decide", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from src.clean import build_hourly

    h, _, _ = build_hourly()
    f = build_features(h)
    months = list(CV) + sorted({m for v in REPORT.values() for m in v})
    tuned = C.MODELS_DIR / "lgbm_best_params.json"
    params = json.loads(tuned.read_text()) if tuned.exists() else None
    log.info("data to %s | features %d | tuned params: %s", f.loc[f[TARGET].notna(), "delivery_day"].max().date(),
             len(feature_columns()), params is not None)
    todo = [a.candidate] if a.candidate else ([] if a.decide else [BASELINE] + CANDIDATES)
    for c in todo:
        if a.candidate or not _cache(c).exists():
            p = run_candidate(f, c, params, months)
            p.to_parquet(_cache(c))
            log.info("%s cached (%d hours)", c, len(p))
    if a.candidate:
        return
    preds = {c: pd.read_parquet(_cache(c)) for c in [BASELINE] + CANDIDATES}
    naive = f["price_lag24"]                                                      # same hour of D-1
    res, members = score(preds, naive)
    res.round(4).to_csv(C.REPORTS / "live_res_forecast.csv", index=False)
    members.round(4).to_csv(C.REPORTS / "live_res_forecast_members.csv", index=False)

    cv = res[(res["window"] == CV_NAME) & (res["scenario"] == DECIDE_SCENARIO)].set_index("candidate")
    cv = cv.rename(columns={"dm_stat_vs_keep_live": "dm_stat", "dm_p_vs_keep_live": "dm_p"})
    passing, choice = passes(cv)
    keep = res[(res["window"] == CV_NAME) & (res["candidate"] == BASELINE)].set_index("scenario")
    choice_doc = dict(
        choice=choice, candidates_passing=passing, baseline=BASELINE, decided_on=f"{CV_NAME}, scenario '{DECIDE_SCENARIO}'",
        rule=f"CV MAE at least {MIN_GAIN} EUR/MWh lower than keep under live inputs and Diebold-Mariano p < {ALPHA} with the "
             "candidate better; several pass -> lowest CV MAE",
        cost_of_missing_wind_solar=dict(mae_asis=round(float(keep.loc["asis", "mae"]), 3),
                                        mae_live=round(float(keep.loc["live", "mae"]), 3),
                                        delta=round(float(keep.loc["live", "mae"] - keep.loc["asis", "mae"]), 3),
                                        dm_p=round(float(keep.loc["live", "dm_p_vs_keep_asis"]), 4)),
        cost_of_missing_load_too=dict(mae_live_noload=round(float(keep.loc["live_noload", "mae"]), 3),
                                      delta_vs_live=round(float(keep.loc["live_noload", "mae"] - keep.loc["live", "mae"]), 3),
                                      dm_p_vs_live=round(float(keep.loc["live_noload", "dm_p_vs_keep_live"]), 4)),
        cv={c: dict(mae=round(float(cv.loc[c, "mae"]), 3), delta=round(float(cv.loc[c, "delta_vs_keep_live"]), 3),
                    dm_p=None if c == BASELINE else round(float(cv.loc[c, "dm_p"]), 4)) for c in cv.index},
        holdout_note="Aug-Oct 2026 and November are reported only; the holdout has been inspected before and is not untouched.",
        preregistration="docs/experiments/2026-12-live-res-forecast.md")
    (C.REPORTS / "live_res_forecast_choice.json").write_text(json.dumps(choice_doc, indent=2) + "\n")
    print(res[["window", "candidate", "scenario", "mae", "surge_mae", "delta_vs_keep_live", "dm_p_vs_keep_live",
               "delta_vs_keep_asis", "dm_p_vs_keep_asis"]].round(3).to_string(index=False))
    print(json.dumps(choice_doc, indent=2))


if __name__ == "__main__":
    main()
