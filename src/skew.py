"""Train/live skew (ADR-0003 #19): do the delivery day's feature rows look like the rows the model was trained on?

A feature built differently at forecast time than in training (a source renamed, a unit changed, a join that silently
returns nothing) does not raise anything: the model just forecasts from values it never saw. Per feature this compares the
live rows with the training rows (delivery days up to the bundle's `trained_until`):

    live_missing     share of the live rows without a value      (flag: TRAIN_MISSING + 0.5 or more)
    train_missing    the same in training
    outside          share of live values outside the training's 0.5-99.5 % range   (flag: 0.5 or more)

reports/feature_skew.csv keeps one row per flagged feature and day for the last KEEP_DAYS days (an empty day means none
flagged); the run notes how many features were flagged. It reports; it does not change the forecast.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src import config as C

log = logging.getLogger("skew")
OUT = C.REPORTS / "feature_skew.csv"
KEEP_DAYS = 60
MISSING_JUMP = 0.5
OUTSIDE_SHARE = 0.5
COLUMNS = ["delivery_day", "feature", "live_missing", "train_missing", "outside", "train_p005", "train_p995", "live_mean"]


def compare(train: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in live.columns:
        tr = pd.to_numeric(train[c], errors="coerce") if c in train else pd.Series(dtype=float)
        lv = pd.to_numeric(live[c], errors="coerce")
        lo, hi = (float(tr.quantile(0.005)), float(tr.quantile(0.995))) if tr.notna().any() else (float("nan"), float("nan"))
        vals = lv.dropna()
        outside = float(((vals < lo) | (vals > hi)).mean()) if len(vals) and tr.notna().any() else 0.0
        rows.append({"feature": c, "live_missing": round(float(lv.isna().mean()), 3),
                     "train_missing": round(float(tr.isna().mean()) if len(tr) else 1.0, 3), "outside": round(outside, 3),
                     "train_p005": lo, "train_p995": hi, "live_mean": float(vals.mean()) if len(vals) else float("nan")})
    out = pd.DataFrame(rows)
    if out.empty:
        return out.assign(flag=pd.Series(dtype=bool))
    out["flag"] = (out["live_missing"] >= out["train_missing"] + MISSING_JUMP) | (out["outside"] >= OUTSIDE_SHARE)
    return out


def check(f: pd.DataFrame, features: list[str], trained_until: str, day: pd.Timestamp, out: Path | None = None) -> dict[str, object]:
    """Compare the delivery day's rows of `f` with the training rows; log flagged features to reports/feature_skew.csv."""
    out = out or OUT
    naive_day = pd.Timestamp(day).tz_localize(None) if pd.Timestamp(day).tzinfo else pd.Timestamp(day)
    live = f.loc[f["delivery_day"] == naive_day, features]
    train = f.loc[f["delivery_day"] <= pd.Timestamp(trained_until), features]
    res = compare(train, live)
    flagged = res[res["flag"]] if len(res) else res
    new = flagged.drop(columns="flag").assign(delivery_day=str(naive_day.date()))
    old = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=COLUMNS)
    keep = old[old["delivery_day"].astype(str) != str(naive_day.date())]
    cutoff = str((naive_day - pd.Timedelta(days=KEEP_DAYS)).date())
    frames = [x for x in (keep[keep["delivery_day"].astype(str) > cutoff], new[COLUMNS]) if len(x)]
    (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)).to_csv(out, index=False)
    for r in flagged.to_dict("records"):
        log.warning("feature skew %s: missing %.0f%% live vs %.0f%% in training, %.0f%% outside the training range",
                    r["feature"], 100 * float(r["live_missing"]), 100 * float(r["train_missing"]), 100 * float(r["outside"]))
    return {"features": len(res), "flagged": int(len(flagged)), "flagged_names": flagged["feature"].tolist()[:10]}
