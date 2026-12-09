"""Pooled regional training, pre-registered in docs/experiments/2026-12-pooled-regional.md.

    python -m src.experiments.pooled_regional_experiment

Bulgaria clears at almost the same price as Romania and Hungary, and its surges are regional coupling events. This study
trains the production LightGBM member on Bulgarian rows plus Romanian (and Hungarian) rows built the same way, with a
zone indicator, and scores it on Bulgarian hours only:

    base    production LightGBM member: tuned parameters, production features, Bulgarian rows only
    pool2   the same model trained on BG + RO rows, plus the zone flags
    pool3   the same model trained on BG + RO + HU rows, plus the zone flags

A zone's rows use the same feature names with that zone's own data: its price history (lags, D-1 statistics), its
ENTSO-E day-ahead load / wind / solar forecast, its national holidays. The neighbour block keeps the absolute D-1 prices of
RO, GR and HU, with spreads taken from the row's own price. Inputs that exist only for Bulgaria (weather points, BG flows,
interconnector capacities) are left missing in the other zones' rows. Bulgarian rows are exactly the `base` rows.

RULE (fixed before running), per variant against base on CV months 2024-07..2026-07, all three needed:
    overall CV MAE at least EUR 0.20/MWh lower; Diebold-Mariano p < 0.05 on all hours after Holm correction over the two
    variants; CV surge-hour MAE (top 5 % of CV hours by price) not higher than base. Several pass: lowest CV MAE wins.
    A pass is stage 1 only.

Writes reports/pooled_regional_experiment.csv and reports/pooled_regional_choice.json; hourly predictions go to
data/processed/pooled_regional_preds.parquet. Production is not changed.
"""
from __future__ import annotations

import json
import logging
import time

import holidays
import numpy as np
import pandas as pd

from src import config as C
from src.features import TARGET, build_features, feature_columns

log = logging.getLogger("pooled_regional")

CV = pd.period_range("2024-07", "2026-07", freq="M")
REPORT = {"Holdout Aug - Oct 2026": pd.period_range("2026-08", "2026-10", freq="M"),
          "Nov 2026": pd.period_range("2026-11", "2026-11", freq="M"),
          "Dec 2026 to date": pd.period_range("2026-12", "2026-12", freq="M")}
CV_NAME = "CV Jul 2024 - Jul 2026"
VARIANTS = {"pool2": ["RO"], "pool3": ["RO", "HU"]}
CANDIDATES = list(VARIANTS)
FLAGS = ["zone_RO", "zone_HU"]
MAE_GAIN = 0.20          # overall CV MAE at least EUR 0.20/MWh lower ...
ALPHA = 0.05             # ... Diebold-Mariano p < 0.05 on all hours, Holm-corrected over the candidates ...
SURGE_GUARD = 0.0        # ... and surge-hour MAE not higher than base
LIVE_SURGE_DAYS = ["2026-12-01", "2026-12-03", "2026-12-07"]     # reported only (backtest, not the live record)
BG_ONLY_PREFIXES = ("wfc_", "wact_", "ntc_", "flow_")
BG_ONLY_COLUMNS = ("net_import",)


def zone_hourly(h: pd.DataFrame, zone: str) -> pd.DataFrame:
    """The hourly frame rewritten so that build_features treats `zone` as the target zone."""
    from src.clean import _hourly, _pick
    from src.ingest import load_raw

    z = h.copy()
    z[TARGET] = h[f"price_{zone}"]
    z["load_forecast"] = h[f"reg_load_fc_{zone}"]
    ws = _hourly(load_raw(f"wind_solar_forecast/{zone}")).reindex(h.index)
    solar = _pick(ws, "solar") if not ws.empty else None
    wind_cols = [c for c in ws.columns if "wind" in c.lower()]
    z["solar_forecast"] = solar if solar is not None else np.nan
    z["wind_forecast"] = ws[wind_cols].sum(axis=1, min_count=1) if wind_cols else np.nan
    z["residual_load_forecast"] = z["load_forecast"] - z["wind_forecast"].fillna(0) - z["solar_forecast"].fillna(0)
    for c in z.columns:
        if c.startswith(BG_ONLY_PREFIXES) or c in BG_ONLY_COLUMNS:
            z[c] = np.nan
    return z


def _zone_holidays(f: pd.DataFrame, zone: str) -> pd.DataFrame:
    """Replace the Bulgarian holiday and bridge-day flags by the zone's own."""
    local = f.index.tz_convert(C.LOCAL_TZ)
    d = pd.Series(local.date, index=f.index)
    years = range(local.min().year - 1, local.max().year + 2)
    hol = holidays.country_holidays(zone, years=years)
    is_hol = d.map(lambda x: x in hol)
    prev_d = d.map(lambda x: (x - pd.Timedelta(days=1)) in hol)
    next_d = d.map(lambda x: (x + pd.Timedelta(days=1)) in hol)
    dow = local.day_of_week
    f = f.copy()
    f["is_holiday"] = is_hol.astype(int).values
    f["is_bridge"] = ((((dow == 0) & next_d) | ((dow == 4) & prev_d)) & ~is_hol).astype(int).values
    return f


def zone_frames(h: pd.DataFrame, zones: list[str]) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Feature frames for BG and each extra zone, and the production feature list (identical for every zone)."""
    f_bg = build_features(h)
    feats = feature_columns()
    frames = {"BG": f_bg}
    for zone in zones:
        fz = _zone_holidays(build_features(zone_hourly(h, zone)), zone)
        assert feature_columns() == feats, "feature list differs between zones"
        frames[zone] = fz
    for zone, f in frames.items():
        for flag in FLAGS:
            f[flag] = int(flag == f"zone_{zone}")
    return frames, feats


def pooled_walk_forward(frames: dict[str, pd.DataFrame], zones: list[str], make_model, cols: list[str],
                        months: list[pd.Period], min_train_days: int = 180) -> pd.Series:
    """evaluate.walk_forward with the training rows of `zones` added: train on every zone's delivery days before month m,
    predict the Bulgarian hours of month m. The Bulgarian training rows and the skip rule are those of walk_forward."""
    bg = frames["BG"]
    bg_month = pd.PeriodIndex(bg["delivery_day"], freq="M")
    bg_valid = bg[TARGET].notna()
    months_of = {z: pd.PeriodIndex(frames[z]["delivery_day"], freq="M") for z in zones}
    out = []
    for m in months:
        train_bg = bg_valid & (bg_month < m)
        test = bg_valid & (bg_month == m)
        if train_bg.sum() < min_train_days * 24 or test.sum() == 0:
            continue
        X = [bg.loc[train_bg, cols]]
        y = [bg.loc[train_bg, TARGET]]
        for z in zones:
            fz = frames[z]
            tr = fz[TARGET].notna() & (months_of[z] < m)
            X.append(fz.loc[tr, cols])
            y.append(fz.loc[tr, TARGET])
        model = make_model()
        model.fit(pd.concat(X, ignore_index=True), pd.concat(y, ignore_index=True))
        out.append(pd.Series(model.predict(bg.loc[test, cols]), index=bg.index[test]))
        log.info("%s %s: %d training rows (%d Bulgarian)", "+".join(["BG", *zones]), m, sum(len(v) for v in y), len(y[0]))
    return pd.concat(out) if out else pd.Series(dtype=float)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (step-down, monotone)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    k, out, run = len(items), {}, 0.0
    for i, (name, p) in enumerate(items):
        run = max(run, min(1.0, (k - i) * p))
        out[name] = run
    return out


def decide(cv: pd.DataFrame) -> tuple[list[str], str | None, dict[str, float]]:
    """cv: one row per variant (index) with mae, surge_mae, dm_p. Returns (passing, winner, holm p) under the registered rule."""
    b = cv.loc["base"]
    adj = holm({v: float(cv.loc[v, "dm_p"]) for v in CANDIDATES if v in cv.index})
    passing = [v for v in CANDIDATES if v in cv.index
               and cv.loc[v, "mae"] <= b["mae"] - MAE_GAIN
               and adj[v] < ALPHA
               and cv.loc[v, "surge_mae"] <= b["surge_mae"] + SURGE_GUARD]
    return passing, (min(passing, key=lambda v: cv.loc[v, "mae"]) if passing else None), adj


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from src.clean import build_hourly
    from src.evaluate import diebold_mariano, walk_forward
    from src.models import make_lgbm
    from src.surge import surge_metrics

    t0 = time.time()
    h, _, _ = build_hourly()
    frames, feats = zone_frames(h, sorted({z for zs in VARIANTS.values() for z in zs}))
    log.info("%d production features; rows per zone: %s", len(feats),
             {z: int(f[TARGET].notna().sum()) for z, f in frames.items()})
    months = list(CV) + sorted({m for v in REPORT.values() for m in v})
    params = json.loads((C.MODELS_DIR / "lgbm_best_params.json").read_text())

    preds = {"base": walk_forward(frames["BG"], lambda: make_lgbm(params), feats, months)}
    log.info("base done (%.0f min)", (time.time() - t0) / 60)
    for name, zones in VARIANTS.items():
        preds[name] = pooled_walk_forward(frames, zones, lambda: make_lgbm(params), feats + FLAGS, months)
        log.info("%s done (%.0f min)", name, (time.time() - t0) / 60)

    bg = frames["BG"]
    d = pd.DataFrame(preds)
    d["actual"] = bg.loc[d.index, TARGET]
    d["naive"] = bg.loc[d.index, "price_lag24"]
    d["delivery_day"] = bg.loc[d.index, "delivery_day"]
    d = d.dropna(subset=["actual", "naive", "base", *CANDIDATES])
    d.to_parquet(C.DATA_PROCESSED / "pooled_regional_preds.parquet")

    month = pd.PeriodIndex(d["delivery_day"], freq="M")
    windows = {CV_NAME: month.isin(CV), **{k: month.isin(v) for k, v in REPORT.items()}}
    windows.update({f"Day {x}": d["delivery_day"] == pd.Timestamp(x) for x in LIVE_SURGE_DAYS})
    rows = []
    for win, mask in windows.items():
        g = d[mask]
        if not len(g):
            continue
        for v in ["base", *CANDIDATES]:
            m = surge_metrics(g["actual"], g[v], g["naive"], g["base"], g["delivery_day"])
            if v == "base":
                dm_stat, dm_p = np.nan, np.nan
            else:
                dm_stat, dm_p = diebold_mariano(g["actual"] - g[v], g["actual"] - g["base"], g["delivery_day"])
            rows.append(dict(window=win, variant=v, days=int(g["delivery_day"].nunique()), **m, dm_stat=dm_stat, dm_p=dm_p))
    out = pd.DataFrame(rows)
    b = out[out["variant"] == "base"].set_index("window")
    out["delta_mae"] = out["mae"] - out["window"].map(b["mae"])
    out["delta_surge_mae"] = out["surge_mae"] - out["window"].map(b["surge_mae"])
    out.round(4).to_csv(C.REPORTS / "pooled_regional_experiment.csv", index=False)

    cv = out[out["window"] == CV_NAME].set_index("variant")
    passing, winner, adj = decide(cv)
    (C.REPORTS / "pooled_regional_choice.json").write_text(json.dumps(dict(
        winner=winner, passing=passing, stage="stage 1 (LightGBM member)" if winner else "none passed",
        next_step=("stage 2: pooled training inside the ensemble, run as a registered shadow forecast" if winner
                   else "production unchanged"),
        rule=(f"overall CV MAE at least {MAE_GAIN} EUR/MWh lower than base, Diebold-Mariano p < {ALPHA} on all hours after Holm "
              f"correction over {len(CANDIDATES)} variants, and CV surge-hour MAE not higher than base; lowest CV MAE wins"),
        cv_months=f"{CV[0]}..{CV[-1]}", preregistration="docs/experiments/2026-12-pooled-regional.md",
        cv={v: dict(mae=round(float(cv.loc[v, "mae"]), 3), surge_mae=round(float(cv.loc[v, "surge_mae"]), 2),
                    dm_p=None if v == "base" else round(float(cv.loc[v, "dm_p"]), 4),
                    dm_p_holm=None if v == "base" else round(adj[v], 4)) for v in cv.index},
        runtime_min=round((time.time() - t0) / 60, 1)), indent=2))
    print(out.round(3).to_string(index=False))
    print("passing:", passing, "| winner:", winner)


if __name__ == "__main__":
    main()
