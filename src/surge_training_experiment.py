"""Surge-focused training (ADR-0002 item 3), pre-registered in docs/experiments/2026-12-surge-training.md.

    python -m src.surge_training_experiment

Variants of the production LightGBM member (tuned parameters, production features, monthly refit, expanding window):
    base    all training rows weighted equally
    rw180   rows weighted 0.5 ** (age / 180 days)      (models.Recency)
    rw365   half-life 365 days
    rw730   half-life 730 days
    mix     base + p * (S - base): S = level-adjusted LightGBM trained only on surge-labelled training hours,
            p = unbalanced LightGBM classifier on the same label (production level-relative spike definition)

RULE (fixed before running), per variant against base on CV months 2024-07..2026-07, all three needed:
    surge-hour MAE (top 5 % of CV hours by price) at least EUR 2.0 lower; Diebold-Mariano p < 0.05 on those hours;
    overall MAE at most EUR 0.10 worse. Several pass: lowest CV surge-hour MAE wins. A pass is stage 1 only.

Writes reports/surge_training_experiment.csv and reports/surge_training_choice.json; hourly predictions go to
data/processed/surge_training_preds.parquet. Production is not changed.

    python -m src.surge_training_experiment --scenario-check

Display-only follow-up (not pre-registered, changes no model): would S work as an "if it spikes" price next to the
forecast? Writes reports/surge_scenario_check.csv from the saved predictions.
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from src import config as C
from src.features import TARGET, build_features, feature_columns

log = logging.getLogger("surge_training")
SURGE_GAIN, ALPHA, OVERALL_GUARD, SURGE_Q = 2.0, 0.05, 0.10, 0.95
CV = pd.period_range("2024-07", "2026-07", freq="M")
REPORT = {"Holdout Aug - Oct 2026": pd.period_range("2026-08", "2026-10", freq="M"),
          "Surge Oct 2026": pd.period_range("2026-10", "2026-10", freq="M"),
          "Nov 2026": pd.period_range("2026-11", "2026-11", freq="M")}
HALF_LIVES = {"rw180": 180.0, "rw365": 365.0, "rw730": 730.0}
CANDIDATES = list(HALF_LIVES) + ["mix"]
CV_NAME = "CV Jul 2024 - Jul 2026"


def surge_label(y: pd.Series, level: pd.Series, train: pd.Series) -> tuple[pd.Series, float]:
    """Production spike definition (ml_plus.fit_spike_model): price minus the D-1 daily mean above the training P95 excess.
    The threshold uses training rows only."""
    dev = y - level
    ok = train & dev.notna()
    thr = float(dev[ok].quantile(SURGE_Q))
    return (dev > thr) & dev.notna(), thr


def blend(base: np.ndarray, surge: np.ndarray, p: np.ndarray) -> np.ndarray:
    return base + np.clip(p, 0.0, 1.0) * (surge - base)


def surge_metrics(actual: pd.Series, pred: pd.Series, naive: pd.Series, ref: pd.Series, day: pd.Series) -> dict:
    """Overall and surge-hour errors of `pred`, and the surge-hour DM test against `ref` (the base variant)."""
    from src.evaluate import diebold_mariano
    a = actual.to_numpy(float)
    surge = a >= np.quantile(a, SURGE_Q)
    e, er, en = (actual - pred), (actual - ref), (actual - naive)
    out = dict(hours=int(len(a)), surge_hours=int(surge.sum()), surge_threshold=float(np.quantile(a, SURGE_Q)),
               mae=float(e.abs().mean()), bias=float((pred - actual).mean()), skill=float(1 - e.abs().mean() / en.abs().mean()),
               surge_mae=float(e[surge].abs().mean()), surge_bias=float((pred - actual)[surge].mean()),
               surge_skill=float(1 - e[surge].abs().mean() / en[surge].abs().mean()))
    if pred.equals(ref):
        out.update(surge_dm_stat=np.nan, surge_dm_p=np.nan)
    else:
        out["surge_dm_stat"], out["surge_dm_p"] = diebold_mariano(e[surge], er[surge], day[surge])
    return out


def decide(cv: pd.DataFrame) -> tuple[list[str], str | None]:
    """cv: one row per variant (index) with mae, surge_mae, surge_dm_p. Returns (passing, winner) under the registered rule."""
    b = cv.loc["base"]
    passing = [v for v in CANDIDATES if v in cv.index
               and cv.loc[v, "surge_mae"] <= b["surge_mae"] - SURGE_GAIN
               and cv.loc[v, "surge_dm_p"] < ALPHA
               and cv.loc[v, "mae"] <= b["mae"] + OVERALL_GUARD]
    return passing, (min(passing, key=lambda v: cv.loc[v, "surge_mae"]) if passing else None)


def _mix_parts(f: pd.DataFrame, feats: list[str], months: list[pd.Period]) -> pd.DataFrame:
    """Walk-forward S (surge model) and p (surge probability) for every test month."""
    import lightgbm as lgb

    from src.models import LGBM_DEFAULT, LevelAdjusted, make_lgbm

    level_cols = [c for c in ("price_d1_mean", "price_7d_mean") if c not in feats]
    s_feats = feats + level_cols                          # LevelAdjusted reads the level columns
    dmonth = pd.PeriodIndex(f["delivery_day"], freq="M")
    valid = f[TARGET].notna()
    level = f["price_d1_mean"].fillna(f["price_7d_mean"])
    out = []
    for m in months:
        train, test = valid & (dmonth < m), valid & (dmonth == m)
        if train.sum() < 180 * 24 or test.sum() == 0:
            continue
        lab, thr = surge_label(f[TARGET], level, train)
        tr_s = train & lab
        s = LevelAdjusted(make_lgbm()).fit(f.loc[tr_s, s_feats], f.loc[tr_s, TARGET])
        clf = lgb.LGBMClassifier(objective="binary", **{**LGBM_DEFAULT, "n_estimators": 400})
        clf.fit(f.loc[train, feats], lab[train].astype(int))
        out.append(pd.DataFrame({"S": s.predict(f.loc[test, s_feats]), "p": clf.predict_proba(f.loc[test, feats])[:, 1],
                                 "surge_label": lab[test].astype(int), "label_threshold": thr}, index=f.index[test]))
        log.info("mix %s: %d surge training hours (threshold +%.1f over D-1 mean)", m, int(tr_s.sum()), thr)
    return pd.concat(out)


def scenario_check(d: pd.DataFrame, medium: float = C.SPIKE_RISK_MEDIUM) -> pd.DataFrame:
    """Could S be shown as an 'if it spikes' price? Its error on the hours that display would cover.

    Display-only follow-up, run after the experiment and not pre-registered: it changes no model.
    Per window: on hours with surge probability >= medium, S and the base forecast against the actual price,
    split by whether the hour turned out to be a surge.
    """
    month = pd.PeriodIndex(d["delivery_day"], freq="M")
    windows = {CV_NAME: month.isin(CV), **{k: month.isin(v) for k, v in REPORT.items() if k != "Surge Oct 2026"}}
    rows = []
    for win, mask in windows.items():
        g = d[mask]
        if not len(g):
            continue
        hit, flag = g["surge_label"] == 1, g["p"] >= medium
        err = lambda c, k, g=g: float((g.loc[k, c] - g.loc[k, "actual"]).abs().mean()) if k.any() else np.nan
        bias = lambda c, k, g=g: float((g.loc[k, c] - g.loc[k, "actual"]).mean()) if k.any() else np.nan
        near = lambda c, k, g=g: float(((g.loc[k, c] - g.loc[k, "actual"]).abs() <= 0.25 * g.loc[k, "actual"].abs()).mean()) if k.any() else np.nan
        rows.append(dict(window=win, hours=len(g), flagged_hours=int(flag.sum()),
                         surge_rate_flagged=float(hit[flag].mean()) if flag.any() else np.nan,
                         flagged_surged_hours=int((flag & hit).sum()),
                         s_err_surged=err("S", flag & hit), base_err_surged=err("base", flag & hit),
                         s_bias_surged=bias("S", flag & hit), base_bias_surged=bias("base", flag & hit),
                         s_within25_surged=near("S", flag & hit), base_within25_surged=near("base", flag & hit),
                         s_err_quiet=err("S", flag & ~hit), base_err_quiet=err("base", flag & ~hit),
                         s_bias_quiet=bias("S", flag & ~hit), base_bias_quiet=bias("base", flag & ~hit)))
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from src.clean import build_hourly
    from src.evaluate import walk_forward
    from src.models import Recency, make_lgbm

    t0 = time.time()
    h, _, _ = build_hourly()
    f = build_features(h)
    feats = feature_columns()
    log.info("%d production features; level columns in features: %s", len(feats),
             [c for c in ("price_d1_mean", "price_7d_mean") if c in feats])
    months = list(CV) + sorted({m for v in REPORT.values() for m in v})
    params = json.loads((C.MODELS_DIR / "lgbm_best_params.json").read_text())

    preds = {"base": walk_forward(f, lambda: make_lgbm(params), feats, months)}
    log.info("base done (%.0f min)", (time.time() - t0) / 60)
    for name, hl in HALF_LIVES.items():
        preds[name] = walk_forward(f, lambda hl=hl: Recency(make_lgbm(params), hl), feats, months)
        log.info("%s done (%.0f min)", name, (time.time() - t0) / 60)
    parts = _mix_parts(f, feats, months)
    d = pd.DataFrame(preds).join(parts, how="left")
    d["mix"] = blend(d["base"].to_numpy(), d["S"].to_numpy(), d["p"].to_numpy())
    d["actual"] = f.loc[d.index, TARGET]
    d["naive"] = f.loc[d.index, "price_lag24"]
    d["delivery_day"] = f.loc[d.index, "delivery_day"]
    d = d.dropna(subset=["actual", "naive", "base", "mix"] + list(HALF_LIVES))
    d.to_parquet(C.DATA_PROCESSED / "surge_training_preds.parquet")
    log.info("all variants done (%.0f min)", (time.time() - t0) / 60)

    month = pd.PeriodIndex(d["delivery_day"], freq="M")
    windows = {CV_NAME: month.isin(CV), **{k: month.isin(v) for k, v in REPORT.items()}}
    rows = []
    for win, mask in windows.items():
        g = d[mask]
        if not len(g):
            continue
        a = g["actual"].to_numpy(float)
        surge = a >= np.quantile(a, SURGE_Q)
        for v in ["base"] + CANDIDATES:
            m = surge_metrics(g["actual"], g[v], g["naive"], g["base"], g["delivery_day"])
            extra = dict(mean_p_surge=float(g.loc[surge, "p"].mean()), mean_p_other=float(g.loc[~surge, "p"].mean())) if v == "mix" else {}
            rows.append(dict(window=win, variant=v, days=int(g["delivery_day"].nunique()), **m, **extra))
    out = pd.DataFrame(rows)
    b = out[out["variant"] == "base"].set_index("window")
    out["delta_mae"] = out["mae"] - out["window"].map(b["mae"])
    out["delta_surge_mae"] = out["surge_mae"] - out["window"].map(b["surge_mae"])
    out.round(4).to_csv(C.REPORTS / "surge_training_experiment.csv", index=False)

    cv = out[out["window"] == CV_NAME].set_index("variant")
    passing, winner = decide(cv)
    (C.REPORTS / "surge_training_choice.json").write_text(json.dumps(dict(
        winner=winner, passing=passing, stage="stage 1 (LightGBM member)" if winner else "none passed",
        next_step="stage 2: apply the winner to the adaptive ensemble, same rule" if winner else "production unchanged",
        rule=(f"CV surge-hour MAE at least {SURGE_GAIN} EUR/MWh lower than base, Diebold-Mariano p < {ALPHA} on those hours, "
              f"and overall CV MAE at most {OVERALL_GUARD} EUR/MWh worse; lowest CV surge-hour MAE wins"),
        cv_months=f"{CV[0]}..{CV[-1]}", preregistration="docs/experiments/2026-12-surge-training.md",
        cv={v: dict(mae=round(float(cv.loc[v, "mae"]), 3), surge_mae=round(float(cv.loc[v, "surge_mae"]), 2),
                    surge_dm_p=None if v == "base" else round(float(cv.loc[v, "surge_dm_p"]), 4)) for v in cv.index},
        runtime_min=round((time.time() - t0) / 60, 1)), indent=2))
    print(out.round(3).to_string(index=False))
    print("passing:", passing, "| winner:", winner)


if __name__ == "__main__":
    import sys

    if "--scenario-check" in sys.argv:          # display-only follow-up on the saved predictions (seconds)
        sc = scenario_check(pd.read_parquet(C.DATA_PROCESSED / "surge_training_preds.parquet"))
        sc.round(4).to_csv(C.REPORTS / "surge_scenario_check.csv", index=False)
        print(sc.round(1).T.to_string())
    else:
        main()
