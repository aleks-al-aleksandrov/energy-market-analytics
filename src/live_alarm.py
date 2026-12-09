"""A live alarm with its rule fixed in advance: when should the model be re-tested?

Written on 2 December 2026, before the rule was computed on any live data. Over the last 30 scored live days (at least 20):

    skill     = 1 - mean daily MAE of the model / mean daily MAE of "same hour yesterday"
    skill CI  = 95 % bootstrap interval over days (5000 resamples, seed 0)
    coverage  = share of hours inside the 10-90 % band

    retest    the model is clearly worse than naive (upper end of the skill CI below 0), or coverage is below 71 %,
              the worst 30-day coverage the band had in the 25-month back-test
    watch     skill below 0, or coverage below 75 %, or (added 10 Dec 2026, D1, before it was computed on live days) the
              band's interval score worse than the naive band's, over the days of the window that have both (at least 20)
    ok        otherwise
    collecting   fewer than 20 scored days

Days whose forecast ran with missing recent prices (price_gap_hours > 0, and 2026-12-01, the day that exposed the problem)
are reported but not counted: the alarm is about the model, and data gaps have their own warning.

"retest" opens a GitHub issue from the daily workflow; it does not change the model. A re-test follows the usual route: a
pre-set rule on the walk-forward CV months.

Usage: python -m src.live_alarm   (writes reports/live_alarm.json; called by predict_next_day)
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import config as C

log = logging.getLogger("live_alarm")
OUT = C.REPORTS / "live_alarm.json"
WINDOW, MIN_DAYS = 30, 20
COVER_RETEST, COVER_WATCH = 0.71, 0.75
BACKTEST_SKILL = 0.26
KNOWN_GAP_DAYS = {"2026-12-01"}


def gap_days() -> set[str]:
    days = set(KNOWN_GAP_DAYS)
    p = C.REPORTS / "forecast_log.csv"
    if p.exists():
        fl = pd.read_csv(p)
        if "price_gap_hours" in fl:
            days |= set(fl.loc[pd.to_numeric(fl["price_gap_hours"], errors="coerce").fillna(0) > 0, "delivery_day"].astype(str))
    return days


def evaluate(tr: pd.DataFrame, excluded: set[str] | None = None) -> dict:
    excluded = excluded or set()
    tr = tr.copy()
    tr["delivery_day"] = tr["delivery_day"].astype(str)
    dropped = sorted(set(tr["delivery_day"]) & excluded)
    w = tr[~tr["delivery_day"].isin(excluded)].sort_values("delivery_day").tail(WINDOW)
    out = {"rule": __doc__.split("\n\n")[1].strip(), "window_days": WINDOW, "min_days": MIN_DAYS, "days": int(len(w)),
           "excluded_days": dropped, "backtest_skill": BACKTEST_SKILL,
           "thresholds": {"coverage_retest": COVER_RETEST, "coverage_watch": COVER_WATCH}}
    if len(w) < MIN_DAYS:
        return out | {"status": "collecting", "reason": f"{len(w)} of {MIN_DAYS} scored days"}
    m, n = w["mae_model"].to_numpy(), w["mae_naive"].to_numpy()
    skill = 1 - m.mean() / n.mean()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(w), size=(5000, len(w)))
    boot = 1 - m[idx].mean(axis=1) / n[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    cover = float((w["coverage_10_90"] * w["hours"]).sum() / w["hours"].sum())
    band = _band_scores(w)
    reasons = []
    if hi < 0:
        reasons.append("model clearly worse than naive")
    if cover < COVER_RETEST:
        reasons.append(f"band coverage {cover:.0%} below {COVER_RETEST:.0%}")
    status = "retest" if reasons else None
    if status is None:
        if skill < 0:
            reasons.append("model behind naive on average")
        if cover < COVER_WATCH:
            reasons.append(f"band coverage {cover:.0%} below {COVER_WATCH:.0%}")
        if band and band["interval_score"] > band["interval_score_naive"]:
            reasons.append(f"band score €{band['interval_score']:.0f} worse than the naive band's €{band['interval_score_naive']:.0f}")
        status = "watch" if reasons else "ok"
    return out | {"status": status, "reason": "; ".join(reasons) or "within expectations",
                  "skill": round(float(skill), 4), "skill_ci95": [round(float(lo), 4), round(float(hi), 4)],
                  "coverage": round(cover, 4), "from": w["delivery_day"].iloc[0], "to": w["delivery_day"].iloc[-1]} | ({"band": band} if band else {})


def _band_scores(w: pd.DataFrame) -> dict:
    """Hour-weighted interval scores of the model band and the naive band over the window's days that have both (D1)."""
    need = {"interval_score", "interval_score_naive"}
    if not need <= set(w.columns):
        return {}
    b = w.dropna(subset=list(need))
    if len(b) < MIN_DAYS:
        return {}
    h = b["hours"].astype(float)
    return {"days": int(len(b)), **{c: round(float((b[c].astype(float) * h).sum() / h.sum()), 2) for c in sorted(need)}}


def update() -> dict | None:
    p = C.REPORTS / "live_track_record.csv"
    if not p.exists():
        return None
    res = evaluate(pd.read_csv(p), gap_days())
    OUT.write_text(json.dumps(res, indent=2))
    log.info("live alarm: %s (%s)", res["status"], res["reason"])
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(update(), indent=2))
