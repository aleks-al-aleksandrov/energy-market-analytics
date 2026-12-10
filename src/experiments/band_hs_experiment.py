"""CV arm of the hour-and-side band, pre-registered in docs/experiments/2026-12-shadow-adr0004.md (`band_hs`).

    production   the adaptive conformal band (calibrate.aci_offsets: 180-day window, gamma 0.10), one offset per side
    band_hs      the same update run separately on the hours of each day part: eight (side, part) offsets

Both start from the same centred raw quantile band (calibrate.centred_history). Day parts by the Sofia-time start of the
delivery period: night 22:00-05:59, morning 06:00-09:59, midday 10:00-16:59, evening 17:00-21:59.

RULE (ADR-0004 band route, CV months only, hours where both bands exist): daily interval score lower with Diebold-Mariano
p < 0.05, and each side's miss rate within 5 points of 10 %. Pass -> adopted by the CV arm. Fail but not significantly worse
-> the shadow arm. Significantly worse (p < 0.05, higher score) -> stop. Reported only: the holdout, each day part.

Usage: python -m src.experiments.band_hs_experiment   (writes reports/band_hs_experiment.csv and reports/band_hs_choice.json)
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import config as C
from src.calibrate import aci_offsets, apply, centred_history
from src.evaluate import diebold_mariano, interval_score

log = logging.getLogger("band_hs")
PARTS = {"night": (22, 6), "morning": (6, 10), "midday": (10, 17), "evening": (17, 22)}   # Sofia start hour, [from, to)
TARGET_MISS, MISS_TOL, P_MAX = 0.10, 0.05, 0.05


def day_part(idx: pd.DatetimeIndex) -> np.ndarray:
    """Day part of each delivery period, by the Sofia-time hour it starts in."""
    h = pd.DatetimeIndex(idx).tz_convert("Europe/Sofia").hour.to_numpy()
    out = np.empty(len(h), dtype=object)
    for name, (a, b) in PARTS.items():
        out[(h >= a) & (h < b) if a < b else (h >= a) | (h < b)] = name
    return out


def production_band(base: pd.DataFrame) -> pd.DataFrame:
    off, _ = aci_offsets(base)
    return apply(base, off)[["q10_cal", "q90_cal"]]


def hour_side_band(base: pd.DataFrame) -> pd.DataFrame:
    part = day_part(base.index)
    pieces = []
    for name in PARTS:
        sub = base[part == name]
        off, _ = aci_offsets(sub)
        pieces.append(apply(sub, off)[["q10_cal", "q90_cal"]])
    return pd.concat(pieces).reindex(base.index)


def stats(g: pd.DataFrame, lo: str, hi: str) -> dict:
    y = g["actual"]
    return dict(hours=len(g), interval_score=float(interval_score(y, g[lo], g[hi]).mean()),
                coverage=float(((y >= g[lo]) & (y <= g[hi])).mean()), below=float((y < g[lo]).mean()),
                above=float((y > g[hi]).mean()), width=float((g[hi] - g[lo]).mean()))


def decide(cv: pd.DataFrame) -> dict:
    s_hs = interval_score(cv["actual"], cv["lo_hs"], cv["hi_hs"])
    s_pr = interval_score(cv["actual"], cv["lo_prod"], cv["hi_prod"])
    stat, p = diebold_mariano(s_hs, s_pr, cv["delivery_day"].to_numpy())
    hs = stats(cv, "lo_hs", "hi_hs")
    better = hs["interval_score"] < stats(cv, "lo_prod", "hi_prod")["interval_score"]
    sides_ok = abs(hs["below"] - TARGET_MISS) <= MISS_TOL and abs(hs["above"] - TARGET_MISS) <= MISS_TOL
    if better and p < P_MAX and sides_ok:
        verdict = "adopt"
    elif not better and p < P_MAX:
        verdict = "stop"
    else:
        verdict = "shadow"
    return dict(dm_stat=stat, dm_p=p, lower_score=bool(better), sides_within_5_points=bool(sides_ok), verdict=verdict)


def run() -> dict:
    p = pd.read_csv(C.REPORTS / "predictions.csv", parse_dates=["delivery_day"])
    p["timestamp_utc"] = pd.to_datetime(p["timestamp_utc"], utc=True)
    base = centred_history(p.set_index("timestamp_utc")).dropna(subset=["actual", "q10", "q90"])
    prod, hs = production_band(base), hour_side_band(base)
    d = base[["delivery_day", "split", "actual"]].assign(lo_prod=prod["q10_cal"], hi_prod=prod["q90_cal"],
                                                          lo_hs=hs["q10_cal"], hi_hs=hs["q90_cal"], part=day_part(base.index))
    d = d.dropna(subset=["lo_prod", "lo_hs"])
    rows = []
    for split in ("cv", "holdout"):
        g = d[d["split"] == split]
        for part in ["all", *PARTS]:
            gp = g if part == "all" else g[g["part"] == part]
            for band, lo, hi in (("production", "lo_prod", "hi_prod"), ("band_hs", "lo_hs", "hi_hs")):
                rows.append(dict(split=split, part=part, band=band, **stats(gp, lo, hi)))
    table = pd.DataFrame(rows)
    table.round(4).to_csv(C.REPORTS / "band_hs_experiment.csv", index=False)
    cv = d[d["split"] == "cv"]
    choice = dict(registration="docs/experiments/2026-12-shadow-adr0004.md", rule="ADR-0004 band route on the CV months",
                  cv_days=int(cv["delivery_day"].nunique()), **decide(cv))
    (C.REPORTS / "band_hs_choice.json").write_text(json.dumps(choice, indent=2))
    log.info("band_hs on CV: %s (DM p %.4f)", choice["verdict"], choice["dm_p"])
    return choice


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
