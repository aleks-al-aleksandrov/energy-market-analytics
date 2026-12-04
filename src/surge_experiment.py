"""Surge signals (Step 3a/3b), pre-registered in docs/experiments/2026-12-surge-signals.md:  python -m src.surge_experiment

Variants added to the production LightGBM feature set:
    stress   regional tightness from day-ahead prices up to D-1 (neighbour levels, momentum, coupling)
    genmix   actual generation mix of D-2 (nuclear / lignite availability, gas, hydro, storage)
    hydro    weekly reservoir and hydro storage level, newest value published at least 14 days before D
    all      the three together

RULE (fixed before running): a variant passes stage 1 if, on CV months 2024-07..2026-07, LightGBM MAE is at least
EUR 0.1/MWh lower than `base` AND Diebold-Mariano p < 0.05. Lowest CV MAE wins among passing variants. A pass is stage 1
only: production changes only after the winner also beats the production ensemble (stage 2, a separate run).
Reported only: spike MAE (top 5 % of hours), the Aug-Oct 2026 holdout, the Oct 2026 surge, Nov 2026.

Writes reports/surge_experiment.csv and reports/surge_choice.json. Production is not changed.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import config as C
from src.features import MARKET_TZ, TARGET, _daily_stat_prev, build_features, delivery_day, feature_columns

log = logging.getLogger("surge")
MIN_GAIN, ALPHA = 0.1, 0.05
CV = pd.period_range("2024-07", "2026-07", freq="M")
REPORT = {"Holdout Aug - Oct 2026": pd.period_range("2026-08", "2026-10", freq="M"),
          "Surge Oct 2026": pd.period_range("2026-10", "2026-10", freq="M"),
          "Nov 2026": pd.period_range("2026-11", "2026-11", freq="M")}
HYDRO_LAG_DAYS = 14
COUPLED_EUR = 1.0
GEN = {"nuclear": "gen_nuclear", "lignite": "gen_fossil_brown_coal_lignite", "gas": "gen_fossil_gas",
       "hydro_res": "gen_hydro_water_reservoir", "hydro_ror": "gen_hydro_run_of_river_and_pondage"}


def _daily(s: pd.Series, dday: pd.Series, how: str = "mean") -> pd.Series:
    d = s.groupby(dday.values).agg(how)
    d.index = pd.DatetimeIndex(d.index)
    return d


def stress_features(h: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Regional tightness from day-ahead prices of D-1 and earlier (known on D-2, before gate closure for D)."""
    dday = pd.Series(f["delivery_day"].values, index=f.index)
    out = pd.DataFrame(index=f.index)
    zones = [z for z in C.NEIGHBOUR_ZONES if f"price_{z}" in h]
    d1_mean = pd.DataFrame({z: _daily_stat_prev(h[f"price_{z}"], dday, 1, "mean") for z in zones})
    d1_max = pd.DataFrame({z: _daily_stat_prev(h[f"price_{z}"], dday, 1, "max") for z in zones})
    roll7 = pd.DataFrame({z: dday.map(_daily(h[f"price_{z}"], dday).rolling(7, min_periods=5).mean().shift(1, freq="D")).values
                          for z in zones}, index=f.index)
    out["reg_d1_mean_max"] = d1_mean.max(axis=1)
    out["reg_d1_max"] = d1_max.max(axis=1)
    out["reg_momentum"] = d1_mean.mean(axis=1) - roll7.mean(axis=1)
    out["bg_momentum"] = _daily_stat_prev(h[TARGET], dday, 1, "mean") - dday.map(
        _daily(h[TARGET], dday).rolling(7, min_periods=5).mean().shift(1, freq="D")).values
    out["reg_d1_spread"] = d1_mean.max(axis=1) - d1_mean.min(axis=1)
    for z in ("RO", "GR"):
        if f"price_{z}" in h:
            gap = (h[TARGET] - h[f"price_{z}"]).abs()
            coupled = (gap < COUPLED_EUR).astype(float).where(gap.notna())
            out[f"coupled_{z}_d1"] = _daily_stat_prev(coupled, dday, 1, "mean")
    return out


def genmix_features(h: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Daily means of actual generation on D-2 (all of D-2 is published before gate closure on D-1)."""
    dday = pd.Series(f["delivery_day"].values, index=f.index)
    out = pd.DataFrame(index=f.index)
    for name, col in GEN.items():
        if col in h:
            out[f"gen_d2_{name}"] = _daily_stat_prev(h[col], dday, 2, "mean")
    if "gen_energy_storage" in h:
        net = h["gen_energy_storage"].fillna(0) - h.get("gencons_energy_storage", pd.Series(0.0, index=h.index)).fillna(0)
        out["gen_d2_storage_net"] = _daily_stat_prev(net.where(h["gen_energy_storage"].notna()), dday, 2, "mean")
    for name in ("nuclear", "lignite"):
        col = GEN[name]
        if col in h:
            daily = _daily(h[col], dday)
            ref = daily.rolling(30, min_periods=10).max()
            out[f"gen_d2_{name}_avail"] = dday.map((daily / ref).shift(2, freq="D")).values
    return out


def hydro_features(storage: pd.Series | None, f: pd.DataFrame) -> pd.DataFrame:
    """Reservoir level: newest weekly value whose week started at least HYDRO_LAG_DAYS before D, and its 4-week change."""
    out = pd.DataFrame(index=f.index, columns=["hydro_storage", "hydro_storage_chg4w"], dtype=float)
    if storage is None or not len(storage):
        return out
    s = storage.dropna().sort_index()
    s.index = pd.DatetimeIndex(s.index).tz_convert(MARKET_TZ).tz_localize(None).normalize()
    s = s[~s.index.duplicated(keep="last")]
    w = pd.DataFrame({"week": s.index, "hydro_storage": s.values, "hydro_storage_chg4w": (s - s.shift(4)).values})
    days = pd.DataFrame({"day": pd.DatetimeIndex(f["delivery_day"].unique()).sort_values()})
    days["cutoff"] = days["day"] - pd.Timedelta(days=HYDRO_LAG_DAYS)
    m = pd.merge_asof(days, w, left_on="cutoff", right_on="week", direction="backward").set_index("day")
    dd = pd.Series(f["delivery_day"].values, index=f.index)
    for c in ("hydro_storage", "hydro_storage_chg4w"):
        out[c] = dd.map(m[c]).values
    return out


def load_storage() -> pd.Series | None:
    from src.ingest import load_raw
    raw = load_raw(f"hydro_storage/{C.FOCUS_ZONE}")
    return raw.iloc[:, 0] if len(raw) else None


def candidate_frame(h: pd.DataFrame, f: pd.DataFrame, storage: pd.Series | None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    parts = {"stress": stress_features(h, f), "genmix": genmix_features(h, f), "hydro": hydro_features(storage, f)}
    groups = {k: list(v.columns) for k, v in parts.items()}
    return pd.concat(parts.values(), axis=1), groups


def _metrics(g: pd.DataFrame, col: str) -> dict:
    from src.scorecard import metrics
    return metrics(g["actual"], g[col], g["naive"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from src.clean import build_hourly
    from src.evaluate import diebold_mariano, walk_forward
    from src.models import make_lgbm

    h, _, _ = build_hourly()
    f = build_features(h)
    base = feature_columns()                                       # production LightGBM features (choice respected)
    cand, groups = candidate_frame(h, f, load_storage())
    f = pd.concat([f, cand], axis=1)
    groups["all"] = groups["stress"] + groups["genmix"] + groups["hydro"]
    months = list(CV) + sorted({m for v in REPORT.values() for m in v})
    in_cv = pd.PeriodIndex(f["delivery_day"], freq="M").isin(CV)
    cover = f.loc[in_cv, groups["all"]].notna().mean().round(3)
    log.info("candidate features, share of CV hours with data:\n%s", cover.to_string())

    params_p = C.MODELS_DIR / "lgbm_best_params.json"
    params = json.loads(params_p.read_text()) if params_p.exists() else None
    preds = {}
    for name, extra in [("base", [])] + [(k, groups[k]) for k in ("stress", "genmix", "hydro", "all")]:
        log.info("walk-forward: %s (%d features)", name, len(base) + len(extra))
        preds[name] = walk_forward(f, lambda: make_lgbm(params), base + extra, months)
    d = pd.DataFrame(preds)
    d["actual"] = f.loc[d.index, TARGET]
    d["naive"] = f.loc[d.index, "price_lag24"]
    d["delivery_day"] = f.loc[d.index, "delivery_day"]
    d = d.dropna(subset=["actual", "naive"] + list(preds))
    month = pd.PeriodIndex(d["delivery_day"], freq="M")
    windows = {"CV Jul 2024 - Jul 2026": month.isin(CV), **{k: month.isin(v) for k, v in REPORT.items()}}

    rows = []
    for win, mask in windows.items():
        g = d[mask]
        if not len(g):
            continue
        for name in preds:
            m = _metrics(g, name)
            s, p = (np.nan, np.nan) if name == "base" else diebold_mariano(g["actual"] - g[name], g["actual"] - g["base"], g["delivery_day"])
            rows.append(dict(window=win, variant=name, days=int(g["delivery_day"].nunique()), hours=m["hours"], mae=m["mae"],
                             spike_mae=m["spike_mae"], bias=m["bias"], skill=m["skill"], spike_skill=m["spike_skill"],
                             delta_vs_base=m["mae"] - _metrics(g, "base")["mae"], dm_stat=s, dm_p=p))
    out = pd.DataFrame(rows)
    out.round(4).to_csv(C.REPORTS / "surge_experiment.csv", index=False)

    cvr = out[out["window"] == "CV Jul 2024 - Jul 2026"].set_index("variant")
    passing = [v for v in ("stress", "genmix", "hydro", "all")
               if cvr.loc[v, "delta_vs_base"] <= -MIN_GAIN and cvr.loc[v, "dm_p"] < ALPHA]
    winner = min(passing, key=lambda v: cvr.loc[v, "mae"]) if passing else None
    (C.REPORTS / "surge_choice.json").write_text(json.dumps(dict(
        winner=winner, passing=passing, stage="stage 1 (LightGBM member)" if winner else "none passed",
        next_step="stage 2: test the winner inside the adaptive ensemble" if winner else "production unchanged",
        rule=f"CV MAE at least {MIN_GAIN} EUR/MWh lower than base and Diebold-Mariano p < {ALPHA}; lowest CV MAE wins",
        cv_months=f"{CV[0]}..{CV[-1]}", preregistration="docs/experiments/2026-12-surge-signals.md",
        cv={v: dict(mae=round(float(cvr.loc[v, "mae"]), 3), spike_mae=round(float(cvr.loc[v, "spike_mae"]), 2),
                    dm_p=None if v == "base" else round(float(cvr.loc[v, "dm_p"]), 4)) for v in cvr.index},
        features={k: groups[k] for k in ("stress", "genmix", "hydro")},
        coverage_min={k: float(cover[groups[k]].min()) for k in ("stress", "genmix", "hydro")}), indent=2))
    print(out.round(3).to_string(index=False))
    print("passing:", passing, "| winner:", winner)


if __name__ == "__main__":
    main()
