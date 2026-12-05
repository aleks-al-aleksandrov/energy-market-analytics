"""Can the daily price LEVEL of the forecast be corrected after the fact?

Why: the live investigation (Nov-Dec 2026) split the live error into a within-day SHAPE part, where the ensemble beats
"same hour yesterday" (EUR 27.6 vs 33.5), and a daily LEVEL part, where it lost (day-to-day change correlation 0.76 before
17 Nov, 0.21 after). The band re-test then showed the live band misses come from the level too. This experiment tests
simple level corrections on top of the production forecast (`ada4`, src/ensemble.py). No model is refitted.

Notation for delivery day D: ens = production forecast, L(x) = daily mean of x, e_d = L(ens_d) - L(actual_d) the level
error of an earlier day d. At gate closure every price up to and including D-1 is published, so e_d is known for d <= D-1.

Variants, fixed on 3 December 2026 before the first run:
    production     ens                                                       (what runs now)
    bias 7d        ens - mean(e) over the last 7 days                       (full bias correction)
    bias 7d half   ens - 0.5 * mean(e) over the last 7 days
    bias 3d half   ens - 0.5 * mean(e) over the last 3 days
    anchor 25 %    ens + 0.25 * (L(actual_{D-1}) - L(ens_D))               (level pulled a quarter of the way to yesterday)
    anchor 50 %    ens + 0.50 * (L(actual_{D-1}) - L(ens_D))
    split weights  shape from ens, level from the four members weighted by 1 / MAE^2 of THEIR daily level errors over
                   the last 14 days (the production weights judge members on hourly errors, which mix level and shape)
A variant falls back to `ens` on a day whose correction cannot be computed (the first days of the history).

Decision rule (the one the project has used throughout, src/experiments/phase1_experiment.py): a variant replaces production only if,
on the walk-forward CV months (Jul 2024 - Jul 2026), its MAE is at least EUR 0.1/MWh lower AND the Diebold-Mariano test on
daily losses gives p < 0.05. If several pass, the lowest CV MAE wins. The Aug-Oct 2026 holdout and the live days are
reported only, never used to choose.

Usage: python -m src.experiments.level_experiment   (writes reports/level_experiment.csv and reports/level_choice.json)
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import config as C
from src.evaluate import diebold_mariano

log = logging.getLogger("level_experiment")

MEMBERS_CV = {"lgbm_weekly": "lightgbm", "ridge_weekly": "ridge", "level_weekly": "level", "lear_weekly": "lear"}
MEMBERS = list(MEMBERS_CV.values())
MIN_GAIN, P_MAX = 0.1, 0.05
SPLIT_WINDOW, SPLIT_MIN = 14, 3
VARIANTS = ["production", "bias 7d", "bias 7d half", "bias 3d half", "anchor 25 %", "anchor 50 %", "split weights"]
EXCLUDE_LIVE = {"2026-12-01"}         # ran with missing recent prices (src/gaps.py), as in the live alarm


def _cal(s: pd.Series) -> pd.Series:
    """Daily series on a full calendar (gaps become NaN), so shifts and windows count calendar days."""
    s = s.sort_index()
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))


def _past_mean(e: pd.Series, k: int) -> pd.Series:
    """Mean of e over days D-k .. D-1 (all k must be known)."""
    return _cal(e).shift(1).rolling(k, min_periods=k).mean()


def corrections(d: pd.DataFrame) -> dict[str, pd.Series]:
    """Per delivery day, the additive level correction of each variant (NaN = no correction that day).

    `d` holds hourly rows with delivery_day, actual, ens and (optionally) the four members. Rows whose actual is unknown
    (the day being forecast) are fine: they only need ens and the members.
    """
    day = pd.DatetimeIndex(d["delivery_day"]).normalize()
    L = d.groupby(day)[["ens", "actual"] + [m for m in MEMBERS if m in d]].mean()
    full = d.groupby(day)["actual"].apply(lambda x: x.notna().sum() >= 23)
    L.loc[~full, "actual"] = np.nan                       # a level error needs (almost) every hour of the day
    e = L["ens"] - L["actual"]
    prev = _cal(L["actual"]).shift(1)
    out = {"production": pd.Series(0.0, index=L.index),
           "bias 7d": -_past_mean(e, 7), "bias 7d half": -0.5 * _past_mean(e, 7), "bias 3d half": -0.5 * _past_mean(e, 3),
           "anchor 25 %": 0.25 * (prev.reindex(L.index) - L["ens"]), "anchor 50 %": 0.50 * (prev.reindex(L.index) - L["ens"])}
    ms = [m for m in MEMBERS if m in L]
    if ms:
        lvl_err = pd.DataFrame({m: _cal((L[m] - L["actual"]).abs()) for m in ms})
        past = lvl_err.shift(1).rolling(SPLIT_WINDOW, min_periods=SPLIT_MIN).mean()
        w = 1.0 / past.clip(lower=1e-6) ** 2
        w = w.div(w.sum(axis=1), axis=0).reindex(L.index)
        level = (w * L[ms]).sum(axis=1, min_count=len(ms))
        out["split weights"] = level - L["ens"]
    return {k: v.reindex(L.index) for k, v in out.items()}


def apply(d: pd.DataFrame, corr: dict[str, pd.Series]) -> pd.DataFrame:
    day = pd.DatetimeIndex(d["delivery_day"]).normalize()
    return pd.DataFrame({k: d["ens"].to_numpy() + np.nan_to_num(c.reindex(day).to_numpy()) for k, c in corr.items()},
                        index=d.index)


def score(d: pd.DataFrame, preds: pd.DataFrame, split: str) -> list[dict]:
    m = (d["split"] == split) & d["actual"].notna()
    if not m.any():
        return []
    a, day = d.loc[m, "actual"].to_numpy(), pd.DatetimeIndex(d.loc[m, "delivery_day"]).normalize()
    base = preds.loc[m, "production"].to_numpy()
    rows = []
    for v in preds:
        p = preds.loc[m, v].to_numpy()
        err = p - a
        lvl = pd.Series(err).groupby(day).mean()
        shape = err - lvl.reindex(day).to_numpy()
        _, pval = diebold_mariano(err, base - a, day) if v != "production" else (np.nan, np.nan)
        rows.append(dict(variant=v, split=split, n_days=int(day.nunique()), mae=float(np.abs(err).mean()),
                         level_mae=float(lvl.abs().mean()), shape_mae=float(np.abs(shape).mean()),
                         gain_vs_production=float(np.abs(base - a).mean() - np.abs(err).mean()), dm_p=pval))
    return rows


def _history() -> pd.DataFrame:
    a = pd.read_csv(C.REPORTS / "phase1_predictions.csv", parse_dates=["timestamp_utc", "delivery_day"])
    a = a.rename(columns={"ada4": "ens", **MEMBERS_CV})
    return a[["timestamp_utc", "delivery_day", "split", "actual", "ens", *MEMBERS]]


def _live() -> pd.DataFrame:
    """Every logged forecast (the level history needs earlier days too); only live, gap-free days are scored."""
    from src.ingest import load_raw
    from src.live_alarm import gap_days

    f = pd.read_csv(C.REPORTS / "forecast_log.csv", parse_dates=["timestamp_utc"])
    f = f.rename(columns={"forecast_eur_mwh": "ens"})
    f["timestamp_utc"] = pd.to_datetime(f["timestamp_utc"], utc=True)
    ml = pd.read_csv(C.REPORTS / "member_log.csv", parse_dates=["timestamp_utc"])
    ml["timestamp_utc"] = pd.to_datetime(ml["timestamp_utc"], utc=True)
    d = f.merge(ml[["timestamp_utc", *MEMBERS]], on="timestamp_utc", how="left")
    h = load_raw("prices/BG").iloc[:, 0].resample("1h").mean()
    d["actual"] = h.reindex(pd.DatetimeIndex(d["timestamp_utc"])).to_numpy()
    d["delivery_day"] = pd.to_datetime(d["delivery_day"])
    live = d["is_live"].astype(str).str.lower() == "true"
    bad = d["delivery_day"].dt.strftime("%Y-%m-%d").isin(gap_days() | EXCLUDE_LIVE)
    d["split"] = np.where(live & ~bad, "live", "unscored")
    return d[["timestamp_utc", "delivery_day", "split", "actual", "ens", *MEMBERS]]


def choose(table: pd.DataFrame) -> tuple[str, list[str]]:
    cv = table[(table["split"] == "cv") & (table["variant"] != "production")]
    ok = cv[(cv["gain_vs_production"] >= MIN_GAIN) & (cv["dm_p"] < P_MAX)]
    return (ok.loc[ok["mae"].idxmin(), "variant"] if len(ok) else "production"), list(ok["variant"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    hist = _history()
    rows = []
    pred_hist = apply(hist, corrections(hist))
    rows += score(hist, pred_hist, "cv") + score(hist, pred_hist, "holdout")
    try:
        live = _live()
        rows += score(live, apply(live, corrections(live)), "live")
    except Exception as exc:                  # the live replay is a report, never a reason to fail the experiment
        log.warning("live replay skipped: %s", str(exc)[:160])
    table = pd.DataFrame(rows)
    table.to_csv(C.REPORTS / "level_experiment.csv", index=False)
    winner, passing = choose(table)
    choice = dict(level_correction=winner, candidates_passing=passing,
                  trigger="live investigation 2026-12: the ensemble's within-day shape beats naive, its daily level does not",
                  rule="CV MAE at least EUR 0.1/MWh lower than production and Diebold-Mariano p < 0.05 on the CV months; "
                       "lowest CV MAE among those that pass. Holdout and live are reported only.",
                  cv_months="2024-07..2026-07", excluded_live_days=sorted(EXCLUDE_LIVE),
                  live_days=int(table.loc[table["split"] == "live", "n_days"].max()) if (table["split"] == "live").any() else 0)
    (C.REPORTS / "level_choice.json").write_text(json.dumps(choice, indent=2))
    print(table.round(3).to_string(index=False))
    print(json.dumps(choice, indent=2))


if __name__ == "__main__":
    main()
