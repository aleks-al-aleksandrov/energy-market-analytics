"""Band re-test, triggered by the live alarm on 2 December 2026 (src/live_alarm.py: 62 % live coverage, below 71 %).

Diagnosis before the test: the adaptive band carried its state over from the Aug-Oct 2026 surge, when prices kept landing
above the band. By 17 November the lower side's planned miss rate (alpha_lo) had drifted to 0.27 and the lower edge sat
above the raw 10 % quantile. In November prices fell, 27 % of live hours landed below the band, and with gamma = 0.05 alpha
recovers by about one point a day, so after 12 days it was still at 0.19. The method was not broken; it was slow and
had drifted far.

Variants (all ACI on the production band = quantile band widened to contain the ensemble forecast; only one thing changes):
    production     gamma 0.05, 180-day window, alpha free in [0.005, 0.5]          (what runs now)
    gamma 0.10     faster steps
    gamma 0.20     much faster steps
    window 90      shorter memory of past misses
    bounded        alpha kept in [0.02, 0.20]: a side may plan for at most 20 % misses, at least 2 %
    level          scores divided by the price level known at gate closure (D-1 daily mean, floor EUR 20/MWh), so the band
                   scales with the price level
    level+bounded  both

Decision rule, written before the first run and identical to src/experiments/band_experiment.py (CV months only; holdout and live are
reported, never used to choose): a variant replaces production only if its CV coverage is within 1 point of 80 %, its
worst 30-day CV coverage is at least 1 point better than production's, and its CV width is at most 5 % wider. Among those,
the best worst-30-day coverage wins.

Usage: python -m src.experiments.band_retest   (writes reports/band_retest.csv and reports/band_retest_choice.json)
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import config as C
from src.calibrate import ACI_WINDOW, ALPHA_RANGE, aci_offsets
from src.experiments.band_experiment import MAX_WIDTH_RATIO, MIN_WORST_GAIN, TARGET, TOL_COVER, _history, stats

ACI_GAMMA = 0.05           # production when the re-test ran (pinned, so the table can be reproduced)

log = logging.getLogger("band_retest")
LEVEL_FLOOR = 20.0
BOUNDS = (0.02, 0.20)
VARIANTS = {               # name: (gamma, window, alpha range, scale by level)
    "production": (ACI_GAMMA, ACI_WINDOW, ALPHA_RANGE, False),
    "gamma 0.10": (0.10, ACI_WINDOW, ALPHA_RANGE, False),
    "gamma 0.20": (0.20, ACI_WINDOW, ALPHA_RANGE, False),
    "window 90": (ACI_GAMMA, 90, ALPHA_RANGE, False),
    "bounded": (ACI_GAMMA, ACI_WINDOW, BOUNDS, False),
    "level": (ACI_GAMMA, ACI_WINDOW, ALPHA_RANGE, True),
    "level+bounded": (ACI_GAMMA, ACI_WINDOW, BOUNDS, True),
}
EXCLUDE_LIVE = {"2026-12-01"}      # ran with missing recent prices (src/gaps.py); the forecast, not the band, was wrong


def _prices() -> pd.Series:
    from src.ingest import load_raw
    return load_raw("prices/BG").iloc[:, 0].resample("1h").mean()


def _live(h: pd.Series) -> pd.DataFrame:
    """Live hours with the logged raw quantiles (the band log starts with the adaptive band, 17 Nov 2026)."""
    f = pd.read_csv(C.REPORTS / "forecast_log.csv", parse_dates=["timestamp_utc"])
    f = f[f["is_live"].astype(str).str.lower() == "true"][["timestamp_utc", "delivery_day", "forecast_eur_mwh"]]
    bl = pd.read_csv(C.REPORTS / "band_log.csv", parse_dates=["timestamp_utc"]).rename(columns={"p10_raw": "q10", "p90_raw": "q90"})
    d = f.merge(bl.drop(columns="delivery_day"), on="timestamp_utc").rename(columns={"forecast_eur_mwh": "ens"})
    d["actual"] = h.reindex(pd.DatetimeIndex(d["timestamp_utc"])).to_numpy()
    d = d[~d["delivery_day"].astype(str).isin(EXCLUDE_LIVE)]
    d["delivery_day"], d["split"] = pd.to_datetime(d["delivery_day"]), "live"
    d = d.dropna(subset=["actual", "ens", "q10", "q90"])
    return d[d.groupby("delivery_day")["actual"].transform("size") >= 23]


def level_d1(days: pd.Series, h: pd.Series) -> np.ndarray:
    """Mean BG price of the day before each delivery day (known at gate closure), floored."""
    daily = h.groupby(h.index.tz_convert("Europe/Brussels").tz_localize(None).normalize()).mean()
    lv = daily.reindex(pd.DatetimeIndex(days).normalize() - pd.Timedelta(days=1)).to_numpy()
    return np.maximum(np.nan_to_num(lv, nan=np.nanmedian(daily.to_numpy())), LEVEL_FLOOR)


def run(d: pd.DataFrame, gamma: float, window: int, rng: tuple, scale: np.ndarray) -> pd.DataFrame:
    ens = d["ens"].to_numpy()
    lo, hi = np.minimum(d["q10"].to_numpy(), ens), np.maximum(d["q90"].to_numpy(), ens)
    z = pd.DataFrame({"delivery_day": d["delivery_day"].to_numpy(), "actual": d["actual"].to_numpy() / scale,
                      "q10": lo / scale, "q90": hi / scale}, index=d.index)
    off, _ = aci_offsets(z, gamma=gamma, window=window, alpha_range=rng)
    o = off.reindex(pd.DatetimeIndex(d["delivery_day"]).normalize())
    out = d[["delivery_day", "split", "actual", "ens"]].copy()
    out["p10"] = np.minimum(lo - o["a_lo"].to_numpy() * scale, ens)
    out["p90"] = np.maximum(hi + o["a_hi"].to_numpy() * scale, ens)
    return out.dropna(subset=["p10", "p90"])


def choose(table: pd.DataFrame) -> tuple[str, list[str]]:
    cv = table[table["split"] == "cv"].set_index("variant")
    p = cv.loc["production"]
    ok = cv[(cv["coverage"].sub(TARGET).abs() <= TOL_COVER) & (cv["worst_30d"] >= p["worst_30d"] + MIN_WORST_GAIN)
            & (cv["width"] <= MAX_WIDTH_RATIO * p["width"])].drop(index="production", errors="ignore")
    return (ok["worst_30d"].idxmax() if len(ok) else "production"), list(ok.index)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    h = _prices()
    hist = _history()[["timestamp_utc", "delivery_day", "split", "actual", "ens", "q10", "q90"]]
    d = pd.concat([hist, _live(h)], ignore_index=True)
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"], utc=True)
    d = d.sort_values("timestamp_utc").reset_index(drop=True)
    lv, one = level_d1(d["delivery_day"], h), np.ones(len(d))
    runs = {name: run(d, g, w, r, lv if by_level else one) for name, (g, w, r, by_level) in VARIANTS.items()}
    common = None
    for r in runs.values():
        common = r.index if common is None else common.intersection(r.index)
    rows = [dict(variant=name, split=split, **stats(r.loc[common][r.loc[common, "split"] == split]))
            for name, r in runs.items() for split in ("cv", "holdout", "live") if (r.loc[common, "split"] == split).any()]
    table = pd.DataFrame(rows)
    table.to_csv(C.REPORTS / "band_retest.csv", index=False)
    winner, passing = choose(table)
    g, w, rng, by_level = VARIANTS[winner]
    choice = dict(band=winner, candidates_passing=passing, gamma=g, window_days=w, alpha_range=list(rng), scale_by_level=by_level,
                  level_floor_eur=LEVEL_FLOOR, trigger="live alarm 2026-12-02: 62 % coverage over 21 live days (limit 71 %)",
                  rule="CV coverage within 1 point of 80 %, worst 30-day CV coverage at least 1 point above production, CV width at most "
                       "5 % wider; best worst-30-day coverage wins. Holdout and live are reported only.",
                  live_days=int(table.loc[table["split"] == "live", "n_days"].max()) if (table["split"] == "live").any() else 0,
                  excluded_live_days=sorted(EXCLUDE_LIVE))
    (C.REPORTS / "band_retest_choice.json").write_text(json.dumps(choice, indent=2))
    print(table.round(3).to_string(index=False))
    print(json.dumps(choice, indent=2))


if __name__ == "__main__":
    main()
