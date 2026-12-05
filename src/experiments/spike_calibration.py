"""Is the spike probability a probability? Pre-registered in docs/experiments/2026-12-spike-calibration.md.

    python -m src.experiments.spike_calibration

Candidates for the level-relative spike event (production definition), monthly refit, CV months 2024-07..2026-07:
    balanced        production: LightGBM classifier with balanced class weights
    balanced_prior  its probability corrected for the weighting (odds x n1/n0 of the training rows; ranking unchanged)
    plain           the same classifier without class weights
RULE (fixed before running): lowest CV Brier score wins if it beats `balanced` with Diebold-Mariano p < 0.05 (squared
error, daily blocks); otherwise production is unchanged.
Writes reports/spike_calibration.csv, reports/spike_reliability.csv and reports/spike_calibration_choice.json.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import config as C
from src.features import TARGET, build_features, feature_columns

log = logging.getLogger("spike_calibration")
ALPHA = 0.05
CV = pd.period_range("2024-07", "2026-07", freq="M")
REPORT = {"Holdout Aug - Oct 2026": pd.period_range("2026-08", "2026-10", freq="M"),
          "Nov 2026": pd.period_range("2026-11", "2026-11", freq="M")}
CANDIDATES = ["balanced", "balanced_prior", "plain"]
BANDS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0001]
CV_NAME = "CV Jul 2024 - Jul 2026"


def prior_correct(p: np.ndarray, ratio: float) -> np.ndarray:
    """Undo class weighting: a balanced model's odds are scaled by n0/n1, so multiply them by ratio = n1/n0."""
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return p * ratio / (p * ratio + (1 - p))


def reliability(y: np.ndarray, p: np.ndarray, bands=BANDS) -> pd.DataFrame:
    """Predicted against observed rate by probability band."""
    b = pd.cut(np.asarray(p, dtype=float), bands, right=False, labels=[f"{lo:.0%}-{hi:.0%}" if hi < 1 else f"{lo:.0%}+"
                                                                   for lo, hi in zip(bands[:-1], bands[1:])])
    g = pd.DataFrame({"band": b, "y": np.asarray(y, dtype=float), "p": p}).groupby("band", observed=False)
    return pd.DataFrame({"hours": g.size(), "mean_predicted": g["p"].mean(), "observed_rate": g["y"].mean()}).reset_index()


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
    y, p = np.asarray(y, dtype=int), np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return dict(hours=int(len(y)), event_rate=float(y.mean()), mean_p=float(p.mean()), brier=float(np.mean((p - y) ** 2)),
                log_loss=float(log_loss(y, p, labels=[0, 1])), auc=float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan,
                avg_precision=float(average_precision_score(y, p)) if y.sum() else np.nan)


def decide(cv: pd.DataFrame) -> str:
    """cv: rows per candidate with brier and dm_p (vs balanced). Returns the production choice under the registered rule."""
    best = cv["brier"].idxmin()
    if best != "balanced" and cv.loc[best, "brier"] < cv.loc["balanced", "brier"] and cv.loc[best, "dm_p"] < ALPHA:
        return best
    return "balanced"


def walk_forward(f: pd.DataFrame, feats: list[str], months) -> pd.DataFrame:
    import lightgbm as lgb

    from src.models import LGBM_DEFAULT, make_lgbm_classifier

    dmonth = pd.PeriodIndex(f["delivery_day"], freq="M")
    dev = f[TARGET] - f["price_d1_mean"]
    ok = f[TARGET].notna() & dev.notna()
    out = []
    for m in months:
        tr, te = ok & (dmonth < m), ok & (dmonth == m)
        if tr.sum() < 180 * 24 or te.sum() == 0:
            continue
        thr = dev[tr].quantile(C.SPIKE_QUANTILE)
        y = (dev > thr).astype(int)
        bal = make_lgbm_classifier().fit(f.loc[tr, feats], y[tr])
        plain = lgb.LGBMClassifier(objective="binary", **{**LGBM_DEFAULT, "n_estimators": 400}).fit(f.loc[tr, feats], y[tr])
        pb = bal.predict_proba(f.loc[te, feats])[:, 1]
        ratio = y[tr].sum() / (tr.sum() - y[tr].sum())
        out.append(pd.DataFrame({"y": y[te], "balanced": pb, "balanced_prior": prior_correct(pb, ratio),
                                 "plain": plain.predict_proba(f.loc[te, feats])[:, 1], "ratio": ratio,
                                 "delivery_day": f.loc[te, "delivery_day"]}, index=f.index[te]))
        log.info("%s: event rate in training %.3f, test %.3f", m, y[tr].mean(), y[te].mean())
    return pd.concat(out)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from src.clean import build_hourly
    from src.evaluate import diebold_mariano

    h, _, _ = build_hourly()
    f = build_features(h)
    d = walk_forward(f, feature_columns(), list(CV) + sorted({m for v in REPORT.values() for m in v}))
    month = pd.PeriodIndex(d["delivery_day"], freq="M")
    rows, rel = [], []
    for win, mask in {CV_NAME: month.isin(CV), **{k: month.isin(v) for k, v in REPORT.items()}}.items():
        g = d[mask]
        for c in CANDIDATES:
            s, p = (np.nan, np.nan) if c == "balanced" else diebold_mariano(g["y"] - g[c], g["y"] - g["balanced"], g["delivery_day"],
                                                                            loss="square")
            rows.append(dict(window=win, candidate=c, **scores(g["y"], g[c]), dm_stat=s, dm_p=p))
            if win == CV_NAME:
                rel.append(reliability(g["y"].to_numpy(), g[c].to_numpy()).assign(candidate=c))
    out = pd.DataFrame(rows)
    out.round(5).to_csv(C.REPORTS / "spike_calibration.csv", index=False)
    pd.concat(rel).round(4).to_csv(C.REPORTS / "spike_reliability.csv", index=False)
    cv = out[out["window"] == CV_NAME].set_index("candidate")
    choice = decide(cv)
    (C.REPORTS / "spike_calibration_choice.json").write_text(json.dumps(dict(
        spike_probability=choice, adopted=choice != "balanced",
        risk_levels={"low": "< 10 %", "medium": "10-30 %", "high": ">= 30 %"} if choice != "balanced"
        else {"low": "< 20 %", "medium": "20-50 %", "high": ">= 50 %"},
        rule=f"lowest CV Brier score; replaces balanced only with Diebold-Mariano p < {ALPHA} (squared error, daily blocks)",
        cv_months=f"{CV[0]}..{CV[-1]}", preregistration="docs/experiments/2026-12-spike-calibration.md",
        prior_ratio_last_fold=round(float(d["ratio"].iloc[-1]), 5),
        cv={c: {k: round(float(cv.loc[c, k]), 5) for k in ("brier", "log_loss", "auc", "mean_p", "event_rate", "dm_p") if pd.notna(cv.loc[c, k])}
            for c in CANDIDATES}), indent=2))
    print(out.round(4).to_string(index=False))
    print(pd.concat(rel).round(3).to_string(index=False))
    print("choice:", choice)


if __name__ == "__main__":
    main()
