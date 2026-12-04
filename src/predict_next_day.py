"""Forecast the next delivery day:  python -m src.predict_next_day [--date YYYY-MM-DD]

Loads models/final_models.joblib (written by `run_all --plus`), refreshes the latest
data (only the incomplete month is re-downloaded), deliberately removes every
price at/after the start of the delivery day (information available before gate
closure only), and writes reports/forecast_next_day.csv with the hourly point
forecast, 10/90 % band and spike probability.
"""
from __future__ import annotations

import argparse
import json
import logging

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.features import MARKET_TZ, TARGET, build_features

log = logging.getLogger("predict")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="delivery day (default: tomorrow)")
    ap.add_argument("--no-refresh", action="store_true", help="use cached data only")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    bundle_path = C.MODELS_DIR / "final_models.joblib"
    if not bundle_path.exists():
        raise SystemExit("models/final_models.joblib missing - run `python -m src.run_all --plus` first")
    bundle = joblib.load(bundle_path)

    today = pd.Timestamp.now(tz=MARKET_TZ).normalize()
    day = pd.Timestamp(a.date, tz=MARKET_TZ) if a.date else today + pd.Timedelta(days=1)
    d_start = day.tz_convert("UTC")
    d_end = (day + pd.DateOffset(days=1)).tz_convert("UTC")

    if not a.no_refresh:
        from src.ingest import ingest_entsoe, ingest_fuels, ingest_weather
        start = (day - pd.Timedelta(days=40)).tz_convert(C.LOCAL_TZ).normalize().replace(day=1)
        end = (day + pd.DateOffset(days=2)).tz_convert(C.LOCAL_TZ).normalize()
        ingest_entsoe(start, end, only=["prices", "load_forecast", "wind_solar_forecast", "flows"])
        ingest_weather(start, end, datasets=["weather_fc_d1"])
        ingest_fuels()
        from src.fuels import export_report
        export_report()   # publishes reports/ttf_snapshots.csv (daily TTF log)

    from src.clean import build_hourly
    h, _, _ = build_hourly(end=d_end + pd.Timedelta(hours=1))
    from src import validate
    validate.run(h[h.index < d_start], strict=True, max_age_days=3)        # history up to D-1 must be healthy
    h = h[h.index < d_end]
    actual = h.loc[(h.index >= d_start), TARGET].copy() if TARGET in h else None
    # recent published prices for the API / front end (the full market file is only rewritten at the weekly retrain)
    zone_cols = [c for c in (f"price_{z}" for z in C.PRICE_ZONES) if c in h]
    recent = h.loc[h.index >= d_start - pd.Timedelta(days=90), zone_cols].dropna(how="all").round(2)
    recent.to_csv(C.REPORTS / "market_recent.csv", index_label="timestamp_utc")
    try:                                  # what was visible at this run, with revisions (src/vintage.py, ADR-0001)
        from src import vintage
        vintage.record(h, d_start, d_end)
    except Exception as exc:              # a log problem must never stop the forecast
        log.warning("input vintage skipped: %s", str(exc)[:120])
    # gate-closure information set: no prices of day D (or later) may be visible
    price_cols = [c for c in h.columns if c.startswith("price_")]
    h.loc[h.index >= d_start, price_cols] = np.nan
    # missing recent prices (ENTSO-E publishing late, as on 28-30 Nov 2026) would leave the newest price features empty
    from src import gaps
    gap_hours, gap_rule = gaps.recent_gap_hours(h, d_start, days=3), gaps.production_rule()
    if gap_hours:
        log.warning("%d of the last 72 BG price hours are missing before %s; treatment: %s", gap_hours, day.date(), gap_rule)
        if gap_rule == "persist":
            h, n_filled = gaps.fill_recent_gaps(h, d_start)
            log.warning("filled %d BG price hours with the same hour of the newest day that has one", n_filled)

    f = build_features(h)
    X = f.loc[f["delivery_day"] == day.tz_localize(None), bundle["features"]]
    if X.empty:
        raise SystemExit(f"no feature rows for {day.date()}")
    missing = X[["load_forecast", "wind_forecast", "solar_forecast"]].isna().mean()
    if (missing > 0.5).any():
        log.warning("ENTSO-E day-ahead forecasts for %s not (fully) published yet:\n%s", day.date(), missing)

    m = bundle["models"]
    out = pd.DataFrame(index=X.index)
    out["time_local"] = X.index.tz_convert(C.LOCAL_TZ).strftime("%Y-%m-%d %H:%M")
    out["forecast_eur_mwh"] = m["point"].predict(X)
    out["forecast_lgbm_eur_mwh"] = out["forecast_eur_mwh"]
    if "ridge" in m:      # adaptive ensemble (src/ensemble.py): weights follow each member's errors over the last 14 published days
        try:
            from src import ensemble
            members = pd.DataFrame({"lightgbm": out["forecast_eur_mwh"], "ridge": m["ridge"].predict(X),
                                    "level": m["level"].predict(X)}, index=X.index)
            lear = ensemble.lear_forecast(f, [day.tz_localize(None)]).reindex(X.index)
            if lear.notna().all():
                members["lear"] = lear
            weights = ensemble.member_weights(ensemble.read_log(), h[TARGET], day.tz_localize(None), list(members.columns))
            out["forecast_eur_mwh"] = ensemble.combine(members, weights)
            ensemble.log_members(members, day.tz_localize(None))
            (C.REPORTS / "ensemble_live.json").write_text(json.dumps(
                {"delivery_day": str(day.date()), "weights": {k: round(float(v), 4) for k, v in weights.items()},
                 "window_days": ensemble.WINDOW_DAYS, "rule": "weights proportional to 1 / MAE^2 over the last 14 published days"}, indent=2))
            log.info("ensemble weights: %s", {k: round(v, 2) for k, v in weights.items()})
        except Exception as exc:          # the LightGBM forecast stands if any member fails
            log.warning("ensemble skipped, LightGBM forecast used: %s", str(exc)[:160])
    if "level" in m:      # cross-check: forecast of the deviation from yesterday's mean, and a 50/50 blend (see robust_experiment)
        out["forecast_level_eur_mwh"] = m["level"].predict(X)
        out["forecast_blend_eur_mwh"] = 0.5 * out["forecast_eur_mwh"] + 0.5 * out["forecast_level_eur_mwh"]
    q = np.sort(np.column_stack([m["q10"].predict(X), out["forecast_eur_mwh"], m["q90"].predict(X)]), axis=1)
    out["p10_raw_eur_mwh"], out["p90_raw_eur_mwh"] = q[:, 0], q[:, 2]
    out["p10_eur_mwh"], out["p90_eur_mwh"] = q[:, 0], q[:, 2]
    out["delivery_day"] = str(day.date())
    conf = C.REPORTS / "conformal_offsets.json"
    try:                                  # adaptive band: score the live days whose prices are now published, then log today's
        from src import calibrate
        calibrate.update_live(h[TARGET])
        calibrate.log_raw_band(out)
    except Exception as exc:              # best effort: a band-state problem must never stop the forecast
        log.warning("adaptive band update skipped: %s", str(exc)[:120])
    if conf.exists():   # conformal recalibration (src/calibrate.py): widen each side by its recent out-of-sample miss
        off = json.loads(conf.read_text())
        out["p10_eur_mwh"] = out["p10_raw_eur_mwh"] - off["a_lo"]
        out["p90_eur_mwh"] = out["p90_raw_eur_mwh"] + off["a_hi"]
        out["band_calibrated_as_of"] = off["as_of"]
    # the point forecast (now an ensemble) must sit inside its own band: an adjustment may only ever widen the band around it
    out["p10_eur_mwh"] = np.minimum(out["p10_eur_mwh"], out["forecast_eur_mwh"])
    out["p90_eur_mwh"] = np.maximum(out["p90_eur_mwh"], out["forecast_eur_mwh"])
    if getattr(m["spike"], "class_weight", None) == "balanced":   # one-off: calibrated spike model before the next retrain
        try:                                  # (docs/experiments/2026-12-spike-calibration.md), same rows as the bundle
            from src.ml_plus import fit_spike_model
            rows = f["delivery_day"] <= pd.Timestamp(bundle["trained_until"])
            m["spike"], bundle["spike_excess_threshold_eur"] = fit_spike_model(f[rows], bundle["features"])
            joblib.dump(bundle, bundle_path)
            log.info("spike model refit without class weights (calibrated probability)")
        except Exception as exc:
            log.warning("spike model refit skipped, balanced model used: %s", str(exc)[:120])
    out["spike_probability"] = m["spike"].predict_proba(X)[:, 1]
    if "spike_excess_threshold_eur" in bundle:   # level-relative definition: yesterday's daily mean + the P95 excess
        out["spike_threshold_eur"] = X["price_d1_mean"].to_numpy() + bundle["spike_excess_threshold_eur"]
        out["spike_definition"] = f"price > D-1 mean + {bundle['spike_excess_threshold_eur']:.0f}"
    else:
        out["spike_threshold_eur"] = bundle["spike_threshold_eur"]
        out["spike_definition"] = f"price > {bundle['spike_threshold_eur']:.0f}"
    if actual is not None and actual.notna().any():
        out["actual_eur_mwh"] = actual.reindex(out.index)  # only for back-tests / after publication
    out["delivery_day"] = str(day.date())
    out["model_trained_until"] = bundle["trained_until"]
    out["price_gap_hours"] = gap_hours                    # BG price hours missing in the 72 h before delivery (0 = complete)
    out["gap_treatment"] = gap_rule if gap_hours else "none"
    out["generated_at"] = pd.Timestamp.now(tz=C.LOCAL_TZ).strftime("%Y-%m-%d %H:%M")
    out.round(3).to_csv(C.REPORTS / "forecast_next_day.csv", index_label="timestamp_utc")
    q15_path = C.REPORTS / "forecast_next_day_15min.csv"
    try:                                  # quarter-hour forecast = hourly forecast + within-hour shape (src/quarter_hour.py)
        from src import quarter_hour
        qb = C.MODELS_DIR / quarter_hour.BUNDLE
        if qb.exists():
            q15 = quarter_hour.forecast_quarters(joblib.load(qb), out[["forecast_eur_mwh", "p10_eur_mwh", "p90_eur_mwh"]], f)
            q15["delivery_day"] = str(day.date())
            q15.round(3).to_csv(q15_path, index_label="timestamp_utc")
            from src import live_scores
            live_scores.append_quarters(q15, pd.Timestamp.now(tz="UTC"))
        elif q15_path.exists():
            q15_path.unlink()             # never leave yesterday's quarters next to today's hours
    except Exception as exc:
        log.warning("quarter-hour forecast skipped: %s", str(exc)[:160])
        q15_path.unlink(missing_ok=True)
    from src import track_record
    track_record.append_forecast(out, pd.Timestamp.now(tz="UTC"))     # live track record (only pre-gate-closure runs count)
    track_record.update()
    try:                                  # live alarm with a pre-set rule (src/live_alarm.py): ok / watch / retest
        from src import live_alarm
        live_alarm.update()
    except Exception as exc:
        log.warning("live alarm skipped: %s", str(exc)[:120])
    try:                                  # fixed-window scorecard with spike error (src/scorecard.py, ADR-0001)
        from src import scorecard
        scorecard.update()
    except Exception as exc:
        log.warning("scorecard skipped: %s", str(exc)[:120])
    try:                                  # per-model and 15-minute live scores (reports/live_detail.csv)
        from src import live_scores
        live_scores.update()
    except Exception as exc:
        log.warning("live detail scores skipped: %s", str(exc)[:120])
    try:                                  # live battery: each live forecast's schedule settled at published prices (ADR-0002)
        from src import live_battery
        live_battery.update()
    except Exception as exc:
        log.warning("live battery skipped: %s", str(exc)[:120])
    try:                                  # ENTSOG gas flows + their revision log (ADR-0002 item 4; not a model input yet)
        from src import entsog
        entsog.update()
    except Exception as exc:
        log.warning("ENTSOG gas flows skipped: %s", str(exc)[:120])
    try:                                  # shadow forecasts, never published (docs/experiments/2026-12-shadow-forecasts.md)
        from src import shadow
        shadow.run_daily(f, X, out, bundle, day.tz_localize(None))
    except Exception as exc:
        log.warning("shadow forecasts skipped: %s", str(exc)[:120])
    try:                                  # point-in-time outage snapshot -> a leak-free outage history accumulates from now on
        from src import outages
        outages.record_point_in_time(day)
    except Exception as exc:              # best effort: never fail the forecast because of this
        log.warning("outage snapshot skipped: %s", str(exc)[:80])
    log.info("forecast for %s written (%d hours), mean %.1f EUR/MWh", day.date(), len(out),
             out["forecast_eur_mwh"].mean())
    print(out[["time_local", "forecast_eur_mwh", "p10_eur_mwh", "p90_eur_mwh", "spike_probability"]]
          .round(1).to_string(index=False))


if __name__ == "__main__":
    main()

