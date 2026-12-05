"""ENTSOG gas flows as inputs (ADR-0002 item 4), pre-registered in docs/experiments/2026-12-gas-flows.md.

    python -m src.experiments.gas_experiment

`gas` = production LightGBM features + gas_demand, gas_demand_anom, gas_storage_net from gas day D-3 (src/entsog.py).
RULE (fixed before running), against `base` on CV months 2024-07..2026-07, passes by either route:
    (1) CV MAE at least EUR 0.10 lower and Diebold-Mariano p < 0.05;
    (2) CV surge-hour MAE at least EUR 2.0 lower, DM p < 0.05 on those hours, overall CV MAE at most EUR 0.10 worse.
A pass is stage 1 only. Writes reports/gas_experiment.csv and reports/gas_choice.json; production is not changed.
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from src import config as C
from src import entsog
from src.experiments.surge_training_experiment import ALPHA, CV, CV_NAME, OVERALL_GUARD, REPORT, SURGE_GAIN, surge_metrics
from src.features import TARGET, build_features, feature_columns

log = logging.getLogger("gas")
MIN_GAIN = 0.10
GAS = entsog.GAS_FEATURES


def passes(cv: pd.DataFrame) -> dict:
    """cv: rows base/gas with mae, mae_dm_p, surge_mae, surge_dm_p. Returns which route (if any) passes."""
    b, g = cv.loc["base"], cv.loc["gas"]
    point = bool(g["mae"] <= b["mae"] - MIN_GAIN and g["mae_dm_p"] < ALPHA)
    surge = bool(g["surge_mae"] <= b["surge_mae"] - SURGE_GAIN and g["surge_dm_p"] < ALPHA and g["mae"] <= b["mae"] + OVERALL_GUARD)
    return dict(point_rule=point, surge_rule=surge, passed=point or surge)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from src import entsog
    from src.clean import build_hourly
    from src.evaluate import diebold_mariano, walk_forward
    from src.models import make_lgbm

    h, _, _ = build_hourly()
    f = build_features(h)
    feats = feature_columns()
    f = pd.concat([f, entsog.features(entsog.load(), f["delivery_day"])], axis=1)
    in_cv = pd.PeriodIndex(f["delivery_day"], freq="M").isin(CV)
    log.info("gas features, share of CV hours with data: %s", f.loc[in_cv, GAS].notna().mean().round(3).to_dict())
    months = list(CV) + sorted({m for v in REPORT.values() for m in v})
    params = json.loads((C.MODELS_DIR / "lgbm_best_params.json").read_text())
    preds = {"base": walk_forward(f, lambda: make_lgbm(params), feats, months),
             "gas": walk_forward(f, lambda: make_lgbm(params), feats + GAS, months)}
    d = pd.DataFrame(preds)
    d["actual"], d["naive"], d["delivery_day"] = f.loc[d.index, TARGET], f.loc[d.index, "price_lag24"], f.loc[d.index, "delivery_day"]
    d = d.dropna()
    month = pd.PeriodIndex(d["delivery_day"], freq="M")
    rows = []
    for win, mask in {CV_NAME: month.isin(CV), **{k: month.isin(v) for k, v in REPORT.items()}}.items():
        g = d[mask]
        for v in ("base", "gas"):
            m = surge_metrics(g["actual"], g[v], g["naive"], g["base"], g["delivery_day"])
            s, p = (float("nan"),) * 2 if v == "base" else diebold_mariano(g["actual"] - g[v], g["actual"] - g["base"], g["delivery_day"])
            rows.append(dict(window=win, variant=v, days=int(g["delivery_day"].nunique()), **m, mae_dm_stat=s, mae_dm_p=p))
    out = pd.DataFrame(rows)
    out.round(4).to_csv(C.REPORTS / "gas_experiment.csv", index=False)
    cv = out[out["window"] == CV_NAME].set_index("variant")
    verdict = passes(cv)
    (C.REPORTS / "gas_choice.json").write_text(json.dumps(dict(
        **verdict, stage="stage 1 (LightGBM member)" if verdict["passed"] else "did not pass",
        next_step="stage 2: gas features in every ensemble member, same rule" if verdict["passed"] else "production unchanged",
        rule=(f"CV MAE at least {MIN_GAIN} EUR/MWh lower and DM p < {ALPHA}, or CV surge-hour MAE at least {SURGE_GAIN} lower with "
              f"DM p < {ALPHA} on those hours and overall MAE at most {OVERALL_GUARD} worse"),
        features=GAS, lag_gas_days=entsog.LAG_DAYS, cv_months=f"{CV[0]}..{CV[-1]}",
        preregistration="docs/experiments/2026-12-gas-flows.md",
        cv={v: dict(mae=round(float(cv.loc[v, "mae"]), 3), surge_mae=round(float(cv.loc[v, "surge_mae"]), 2),
                    mae_dm_p=None if v == "base" else round(float(cv.loc[v, "mae_dm_p"]), 4),
                    surge_dm_p=None if v == "base" else round(float(cv.loc[v, "surge_dm_p"]), 4)) for v in cv.index}), indent=2))
    print(out.round(3).to_string(index=False))
    print(verdict)


if __name__ == "__main__":
    main()
