"""If the last few days of prices are missing at forecast time, is it better to fill them by persistence or leave them empty?

For every delivery day D in the evaluation window, the prices of the k days before D (k = 1, 2, 3; all four zones, as in
the 30 Nov 2026 incident) are removed, then the day-ahead forecast is made three ways:
    full      nothing removed (the reference)
    empty     gaps left as missing values (what production did until December 2026)
    persist   each missing hour takes the same hour of the newest day that has it (src/gaps.fill_recent_gaps)
with the production LightGBM point model and the level-adjusted model from models/final_models.joblib.

Decision rule, written before the first run: `persist` goes into production if, for the LightGBM point model, its MAE is lower
than `empty` at every gap length k = 1, 2, 3 over the 365 days before the model's training cut-off. Those days are inside the
model's training period, so the absolute errors are optimistic; the comparison between the two treatments is what counts,
since both use the same model on the same days. Days after the cut-off are reported separately and not used to decide.

Usage: python -m src.experiments.gap_experiment   (writes reports/gap_experiment.csv and reports/gap_choice.json)
"""
from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.features import MARKET_TZ, TARGET, build_features
from src.gaps import fill_recent_gaps, price_columns

log = logging.getLogger("gap_experiment")
GAPS = (1, 2, 3)
WINDOW_DAYS = 365
CONTEXT_DAYS = 40          # history each feature build needs (21-day lags, 7-day rolling stats, margin)


def _forecast(h: pd.DataFrame, day: pd.Timestamp, models: dict, features: list[str]) -> pd.DataFrame:
    f = build_features(h)
    X = f.loc[f["delivery_day"] == day.tz_localize(None), features]
    return pd.DataFrame({name: m.predict(X) for name, m in models.items()}, index=X.index)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    bundle = joblib.load(C.MODELS_DIR / "final_models.joblib")
    models = {k: v for k, v in bundle["models"].items() if k in ("point", "level")}
    cutoff = pd.Timestamp(bundle["trained_until"], tz=MARKET_TZ)
    from src.clean import build_hourly
    h_all, _, _ = build_hourly()
    last = h_all[TARGET].last_valid_index().tz_convert(MARKET_TZ).normalize()
    days = pd.date_range(cutoff - pd.Timedelta(days=WINDOW_DAYS), last - pd.Timedelta(days=1), freq="D", tz=MARKET_TZ)
    pcols = price_columns(h_all)
    rows = []
    for i, day in enumerate(days):
        d_start, d_end = day.tz_convert("UTC"), (day + pd.DateOffset(days=1)).tz_convert("UTC")
        h = h_all[(h_all.index >= d_start - pd.Timedelta(days=CONTEXT_DAYS)) & (h_all.index < d_end)].copy()
        actual = h.loc[h.index >= d_start, TARGET]
        if actual.notna().sum() < 20:
            continue
        h.loc[h.index >= d_start, pcols] = np.nan                       # gate-closure information set
        variants = {"full": h}
        for k in GAPS:
            g = h.copy()
            g.loc[(g.index >= (day - pd.Timedelta(days=k)).tz_convert("UTC")) & (g.index < d_start), pcols] = np.nan
            variants[f"empty_{k}"] = g
            variants[f"persist_{k}"] = fill_recent_gaps(g, d_start)[0]
        for name, hv in variants.items():
            fc = _forecast(hv, day, models, bundle["features"]).join(actual.rename("actual"))
            for m in models:
                err = (fc["actual"] - fc[m]).abs().mean()
                rows.append({"delivery_day": str(day.date()), "variant": name, "model": m, "mae": err,
                             "bias": (fc["actual"] - fc[m]).mean(), "in_training": bool(day < cutoff)})
        if i % 30 == 0:
            log.info("%s (%d/%d)", day.date(), i + 1, len(days))
    res = pd.DataFrame(rows)
    res.to_csv(C.REPORTS / "gap_experiment_daily.csv", index=False)
    summ = (res.groupby(["in_training", "model", "variant"])[["mae", "bias"]].mean().round(2)
            .join(res.groupby(["in_training", "model", "variant"]).size().rename("days")).reset_index())
    summ.to_csv(C.REPORTS / "gap_experiment.csv", index=False)
    ins = summ[summ["in_training"] & (summ["model"] == "point")].set_index("variant")["mae"]
    passed = {k: bool(ins[f"persist_{k}"] < ins[f"empty_{k}"]) for k in GAPS}
    choice = {"choice": "persist" if all(passed.values()) else "empty",
              "rule": "persist is used if its LightGBM MAE is below 'empty' at every gap length 1-3 days, over the 365 days before the training cut-off",
              "passed_by_gap_days": passed, "mae_point": {k: float(v) for k, v in ins.items()},
              "days": int(summ.loc[summ["in_training"], "days"].max()), "trained_until": bundle["trained_until"]}
    (C.REPORTS / "gap_choice.json").write_text(json.dumps(choice, indent=2))
    print(summ.to_string(index=False))
    print(json.dumps(choice, indent=2))


if __name__ == "__main__":
    main()
