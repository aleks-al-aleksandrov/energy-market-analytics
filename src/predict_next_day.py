"""Forecast the next delivery day:  python -m src.predict_next_day [--date YYYY-MM-DD] [--no-refresh] [--resume]

Loads the forecast bundle through the model registry (src/registry.py: checksum and compatibility checked), refreshes the
latest data (only the incomplete month is re-downloaded), deliberately removes every price at/after the start of the
delivery day (information available before gate closure only), and writes reports/forecast_next_day.csv with the hourly
point forecast, 10/90 % band and spike probability.

The run is a list of named steps (src/steps.py); reports/run_manifest.json and reports/run_log.csv record each step's
status, time and error type. Backup chain (src/fallback.py, ADR-0003 #13): adaptive ensemble -> LightGBM alone -> naive,
and the model that made the published forecast is written next to it (`model_used`). Extra steps (scores, alarm, shadow
forecasts, ENTSOG, outage snapshot) never stop the forecast, and the time budget skips them close to gate closure.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
from typing import Any, cast

import numpy as np
import pandas as pd

from src import clock, fallback, registry
from src import config as C
from src.features import MARKET_TZ, TARGET
from src.res_proxy import production_features
from src.steps import Run, markdown, summary

log = logging.getLogger("predict")
FORECAST = C.REPORTS / "forecast_next_day.csv"
QUARTERS = C.REPORTS / "forecast_next_day_15min.csv"


def _args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="delivery day (default: tomorrow)")
    ap.add_argument("--no-refresh", action="store_true", help="use cached data only (also skips the network-only steps)")
    ap.add_argument("--resume", action="store_true", help="skip extra steps already done for this delivery day")
    ap.add_argument("--no-wait", action="store_true",
                    help="publish now even if ENTSO-E's load forecast for the day is not out yet (manual and offline runs)")
    return ap.parse_args(argv)


def _call(module: str, fn: str, *args: Any, **kwargs: Any) -> Any:
    """Import inside the step, so even an import error is recorded as that step's failure."""
    return getattr(importlib.import_module(f"src.{module}"), fn)(*args, **kwargs)


# ------------------------------------------------------------------------------------------------------------------ data
def _refresh(day: pd.Timestamp) -> None:
    from src.fuels import export_report
    from src.ingest import ingest_entsoe, ingest_fuels, ingest_weather
    start = (day - pd.Timedelta(days=40)).tz_convert(C.LOCAL_TZ).normalize().replace(day=1)
    end = (day + pd.DateOffset(days=2)).tz_convert(C.LOCAL_TZ).normalize()
    ingest_entsoe(start, end, only=["prices", "load_forecast", "wind_solar_forecast", "flows"])
    ingest_weather(start, end, datasets=["weather_fc_d1"])
    ingest_fuels()
    export_report()   # publishes reports/ttf_snapshots.csv (daily TTF log)


def _hourly(d_start: pd.Timestamp, d_end: pd.Timestamp, strict: bool) -> pd.DataFrame:
    from src import validate
    from src.clean import build_hourly
    h, _, _ = build_hourly(end=d_end + pd.Timedelta(hours=1))
    validate.run(h[h.index < d_start], strict=strict, max_age_days=3)       # history up to D-1 must be healthy
    return h[h.index < d_end]


def load_forecast_missing(h: pd.DataFrame, d_start: pd.Timestamp, d_end: pd.Timestamp) -> bool:
    """Is ENTSO-E's load forecast for the delivery day not out yet?  True when most of its hours are missing.

    It is published in the morning of D-1: missing in every fetch at or before 05:52 UTC and present in every fetch from
    08:50 UTC (docs/experiments/2026-12-live-res-forecast.md). The model loses about EUR 2.56/MWh of accuracy without it.
    The last hour of the day (00:00-01:00 Sofia time on D+1) always comes with the next day, so one missing hour is normal.
    """
    if "load_forecast" not in h:
        return True
    lf = h.loc[(h.index >= d_start) & (h.index < d_end), "load_forecast"]
    return bool(lf.isna().sum() * 2 > max(len(lf), 1))


def _market_recent(h: pd.DataFrame, d_start: pd.Timestamp) -> None:
    """Recent published prices for the API / front end (the full market file is only rewritten at the weekly retrain)."""
    zone_cols = [c for c in (f"price_{z}" for z in C.PRICE_ZONES) if c in h]
    recent = h.loc[h.index >= d_start - pd.Timedelta(days=90), zone_cols].dropna(how="all").round(2)
    recent.to_csv(C.REPORTS / "market_recent.csv", index_label="timestamp_utc")


# ---------------------------------------------------------------------------------------------------------------- models
def _ensemble(m: dict, X: pd.DataFrame, f: pd.DataFrame, h: pd.DataFrame, day: pd.Timestamp, lgbm: pd.Series) -> np.ndarray:
    """Adaptive ensemble (src/ensemble.py): weights follow each member's errors over the last 14 published days."""
    from src import ensemble
    naive_day = day.tz_localize(None)
    members = pd.DataFrame({"lightgbm": lgbm, "ridge": m["ridge"].predict(X), "level": m["level"].predict(X)}, index=X.index)
    lear = ensemble.lear_forecast(f, [naive_day]).reindex(X.index)
    if lear.notna().all():
        members["lear"] = lear
    weights = ensemble.member_weights(ensemble.read_log(), h[TARGET], naive_day, list(members.columns))
    combined = ensemble.combine(members, weights)
    ensemble.log_members(members, naive_day)
    (C.REPORTS / "ensemble_live.json").write_text(json.dumps(
        {"delivery_day": str(day.date()), "weights": {k: round(float(v), 4) for k, v in weights.items()},
         "window_days": ensemble.WINDOW_DAYS, "rule": "weights proportional to 1 / MAE^2 over the last 14 published days"}, indent=2))
    log.info("ensemble weights: %s", {k: round(v, 2) for k, v in weights.items()})
    return combined


def _band_state(actual: pd.Series, out: pd.DataFrame) -> None:
    """Adaptive band: score the live days whose prices are now published, then log today's raw band (src/calibrate.py)."""
    from src import calibrate
    calibrate.update_live(actual)
    calibrate.log_raw_band(out)


def _model_forecast(bundle: dict, f: pd.DataFrame, h: pd.DataFrame, day: pd.Timestamp,
                    run: Run) -> tuple[pd.DataFrame, str, pd.DataFrame]:
    """Model forecast; returns (forecast, model used, the day's feature rows). The ensemble falls back to LightGBM alone."""
    registry.check_features(bundle, f.columns)
    X = f.loc[f["delivery_day"] == day.tz_localize(None), bundle["features"]]
    if X.empty:
        raise RuntimeError(f"no feature rows for {day.date()}")
    # wind/solar are estimated from the weather forecast (ENTSO-E publishes them after gate closure, src/res_proxy.py); the
    # load forecast is ENTSO-E's own, due two hours before gate closure; its last CET hour belongs to the next Sofia day.
    missing = X[["load_forecast", "wind_forecast", "solar_forecast"]].isna().mean()
    if (missing > 0.5).any():
        log.warning("inputs for %s not (fully) available yet (load: ENTSO-E; wind/solar: weather-based estimate):\n%s",
                    day.date(), missing)

    m = bundle["models"]
    out = pd.DataFrame(index=X.index)
    out["forecast_eur_mwh"] = m["point"].predict(X)
    out["forecast_lgbm_eur_mwh"] = out["forecast_eur_mwh"]
    model_used = "lightgbm"
    if "ridge" in m:
        combined = run.step("ensemble", _ensemble, m, X, f, h, day, out["forecast_lgbm_eur_mwh"], skippable=False)
        if combined is not None:
            out["forecast_eur_mwh"] = combined
            model_used = "ensemble"
    if "level" in m:      # cross-check: forecast of the deviation from yesterday's mean, and a 50/50 blend (see robust_experiment)
        out["forecast_level_eur_mwh"] = m["level"].predict(X)
        out["forecast_blend_eur_mwh"] = 0.5 * out["forecast_eur_mwh"] + 0.5 * out["forecast_level_eur_mwh"]
    # the raw band is moved to sit around the forecast when the bundle has a 50 % model (docs/experiments/2026-12-band-recentre.md);
    # the moved band is what is logged, so the adaptive update keeps scoring what is published
    from src.calibrate import centre_band
    q10, q90 = centre_band(m["q10"].predict(X), m["q90"].predict(X), out["forecast_eur_mwh"].to_numpy(),
                           m["q50"].predict(X) if "q50" in m else None)
    q = np.sort(np.column_stack([q10, out["forecast_eur_mwh"], q90]), axis=1)
    out["p10_raw_eur_mwh"], out["p90_raw_eur_mwh"] = q[:, 0], q[:, 2]
    out["p10_eur_mwh"], out["p90_eur_mwh"] = q[:, 0], q[:, 2]
    out["delivery_day"] = str(day.date())
    run.step("adaptive band state", _band_state, h[TARGET], out, skippable=False)
    conf = C.REPORTS / "conformal_offsets.json"
    if conf.exists():   # conformal recalibration (src/calibrate.py): widen each side by its recent out-of-sample miss
        off = json.loads(conf.read_text())
        out["p10_eur_mwh"] = out["p10_raw_eur_mwh"] - off["a_lo"]
        out["p90_eur_mwh"] = out["p90_raw_eur_mwh"] + off["a_hi"]
        out["band_calibrated_as_of"] = off["as_of"]
    out["spike_probability"] = m["spike"].predict_proba(X)[:, 1]
    if "spike_excess_threshold_eur" in bundle:   # level-relative definition: yesterday's daily mean + the P95 excess
        out["spike_threshold_eur"] = X["price_d1_mean"].to_numpy() + bundle["spike_excess_threshold_eur"]
        out["spike_definition"] = f"price > D-1 mean + {bundle['spike_excess_threshold_eur']:.0f}"
    else:
        out["spike_threshold_eur"] = bundle["spike_threshold_eur"]
        out["spike_definition"] = f"price > {bundle['spike_threshold_eur']:.0f}"
    out["model_trained_until"] = bundle["trained_until"]
    return out, model_used, X


def _naive(h: pd.DataFrame, d_start: pd.Timestamp, d_end: pd.Timestamp, day: pd.Timestamp) -> pd.DataFrame:
    """Last link of the chain: the newest complete day of BG prices, hour by hour, with that rule's own 10-90 % band."""
    fc = fallback.naive_forecast(h[TARGET], d_start, d_end, MARKET_TZ)
    out = pd.DataFrame(index=fc.index)
    out["forecast_eur_mwh"] = fc["forecast_eur_mwh"]
    out["forecast_lgbm_eur_mwh"] = np.nan
    out["p10_raw_eur_mwh"], out["p90_raw_eur_mwh"] = fc["p10_eur_mwh"], fc["p90_eur_mwh"]
    out["p10_eur_mwh"], out["p90_eur_mwh"] = fc["p10_eur_mwh"], fc["p90_eur_mwh"]
    out["delivery_day"] = str(day.date())
    out["spike_probability"] = np.nan
    out["spike_threshold_eur"] = np.nan
    out["spike_definition"] = "unavailable (backup forecast)"
    out["model_trained_until"] = ""
    out["backup_source_day"] = fc.attrs["source_day"]
    log.warning("backup forecast: BG prices of %s copied hour by hour", fc.attrs["source_day"])
    return out


def _quarters(out: pd.DataFrame, f: pd.DataFrame, day: pd.Timestamp) -> bool:
    """Quarter-hour forecast = hourly forecast + within-hour shape (src/quarter_hour.py)."""
    from src import live_scores, quarter_hour
    qb = C.MODELS_DIR / quarter_hour.BUNDLE
    if not qb.exists():
        QUARTERS.unlink(missing_ok=True)
        return False
    q15 = quarter_hour.forecast_quarters(registry.load(qb), out[["forecast_eur_mwh", "p10_eur_mwh", "p90_eur_mwh"]], f)
    q15["delivery_day"] = str(day.date())
    q15.round(3).to_csv(QUARTERS, index_label="timestamp_utc")
    live_scores.append_quarters(q15, clock.now())
    return True


def _write(out: pd.DataFrame) -> None:
    out.round(3).to_csv(FORECAST, index_label="timestamp_utc")


def _github(manifest: dict, **outputs: Any) -> None:
    """Step outputs and the job summary on GitHub Actions; nothing elsewhere."""
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
            fh.writelines(f"{k}={v}\n" for k, v in outputs.items())
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(markdown(manifest) + "\n")


# ------------------------------------------------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> pd.DataFrame | None:
    a = _args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # calendar arithmetic: on clock-change days a delivery day has 23 or 25 hours (src/clock.py)
    day = clock.day_start(a.date, MARKET_TZ) if a.date else clock.next_delivery_day(tz=MARKET_TZ)
    if not a.date and clock.now() >= clock.gate_closure(day):
        # tomorrow's auction has closed: the next forecast that can still be submitted is for the day after. A late run
        # (GitHub starts schedules hours late) must not replace the forecast that was published before the auction.
        day = clock.day_start(day.date() + pd.Timedelta(days=1), MARKET_TZ)
    d_start, d_end = clock.day_bounds(day, MARKET_TZ)
    naive_day = day.tz_localize(None)
    run = Run("predict_next_day", str(day.date()), resume=a.resume)
    # Data failures usually fix themselves on a later scheduled run, so before the last chance they stop this run; from the
    # last chance on, the forecast is made from what is cached (src/fallback.py).
    last_chance = fallback.is_last_chance(day)
    run.note(last_chance=last_chance, refresh=not a.no_refresh)

    bundle = run.step("load models", registry.load_bundle, skippable=False)     # missing or refused -> backup forecast
    if not a.no_refresh:
        run.step("refresh inputs", _refresh, day, required=not last_chance, skippable=False)
    h = run.step("hourly data and validation", _hourly, d_start, d_end, True, required=not last_chance, skippable=False)
    if h is None:
        # last chance with inputs that failed validation: no model is fed them; the backup copies the newest complete day
        h = run.step("hourly data (cached, not validated)", _hourly, d_start, d_end, False, required=True)
        bundle = None
        run.note(inputs_validated=False)
    assert h is not None                     # a required step either returns or raises

    # Too early: without ENTSO-E's load forecast for D the model is about EUR 2.56/MWh worse, and the first published live
    # forecast is the one that counts (the schedule guard stops every later run). So an early run (the Monday 03:00 retrain,
    # an early trigger) publishes nothing and leaves the day to a later run; from the last chance on, it publishes anyway.
    if not (last_chance or a.no_wait) and load_forecast_missing(h, d_start, d_end):
        run.note(waiting="ENTSO-E load forecast for the delivery day not published yet; a later run publishes")
        manifest = run.finish()
        _github(manifest, waiting="true", models_changed=str(bool(registry.SAVED)).lower(), run_status=manifest["status"])
        log.warning("load forecast for %s not out yet: nothing published, a later run (by the last chance at the latest) "
                    "publishes the forecast", day.date())
        return None

    actual = h.loc[(h.index >= d_start), TARGET].copy() if TARGET in h else None
    run.step("recent market prices", _market_recent, h, d_start, skippable=False)
    run.step("input vintage", _call, "vintage", "record", h, d_start, d_end, skippable=False)   # ADR-0001
    h_seen = h.copy()                         # B2: the parity check at the end needs the inputs before the masking and filling below
    # gate-closure information set: no prices of day D (or later) may be visible
    price_cols = [c for c in h.columns if c.startswith("price_")]
    h.loc[h.index >= d_start, price_cols] = np.nan
    # source quality gates (src/quality.py): values a source cannot produce are never fed to the model
    run.step("source quality gates", _call, "quality", "gate", h, d_start, d_end, skippable=False)
    if run.results[-1].error_type == "QualityGateError" and bundle is not None:
        bundle = None
        run.note(quality_gate="failed: backup forecast")
    # missing recent prices (ENTSO-E publishing late, as on 28-30 Nov 2026) would leave the newest price features empty
    from src import gaps
    gap_hours, gap_rule = gaps.recent_gap_hours(h, d_start, days=3), gaps.production_rule()
    if gap_hours:
        log.warning("%d of the last 72 BG price hours are missing before %s; treatment: %s", gap_hours, day.date(), gap_rule)
        if gap_rule == "persist":
            h, n_filled = gaps.fill_recent_gaps(h, d_start)
            log.warning("filled %d BG price hours with the same hour of the newest day that has one", n_filled)

    f = X = None
    model_used = "naive"
    if bundle is not None:
        f = run.step("features", production_features, h, skippable=False)   # wind/solar estimated (src/res_proxy.py)
    if bundle is not None and f is not None and registry.needs_upgrade(bundle):
        bundle = run.step("model upgrade", registry.upgrade, bundle, f, skippable=False) or bundle   # declared upgrades
    res = run.step("model forecast", _model_forecast, bundle, f, h, day, run, skippable=False) \
        if bundle is not None and f is not None else None
    if res is not None:
        out, model_used, X = res
        b = cast(dict, bundle)                                    # a model forecast implies a loaded bundle
        run.step("record live features", _call, "parity", "record", f, b["features"], day, skippable=False)   # B2: checked tomorrow
        skew = run.step("train/live skew", _call, "skew", "check", f, b["features"], b["trained_until"], day)
        if skew is not None:
            run.note(skew_flagged=skew["flagged"])
    else:
        out = cast(pd.DataFrame, run.step("backup forecast (naive)", _naive, h, d_start, d_end, day, required=True))
    assert out is not None

    # the point forecast must sit inside its own band: an adjustment may only ever widen the band around it
    out["p10_eur_mwh"] = np.minimum(out["p10_eur_mwh"], out["forecast_eur_mwh"])
    out["p90_eur_mwh"] = np.maximum(out["p90_eur_mwh"], out["forecast_eur_mwh"])
    out.insert(0, "time_local", cast(pd.DatetimeIndex, out.index).tz_convert(C.LOCAL_TZ).strftime("%Y-%m-%d %H:%M"))
    if actual is not None and actual.notna().any():
        out["actual_eur_mwh"] = actual.reindex(out.index)  # only for back-tests / after publication
    out["delivery_day"] = str(day.date())
    out["model_used"] = model_used                        # ensemble | lightgbm | naive (src/fallback.py)
    out["price_gap_hours"] = gap_hours                    # BG price hours missing in the 72 h before delivery (0 = complete)
    out["gap_treatment"] = gap_rule if gap_hours else "none"
    out["generated_at"] = clock.now(C.LOCAL_TZ).strftime("%Y-%m-%d %H:%M")
    out.index.name = "timestamp_utc"
    # data contract (src/contracts.py): a forecast that breaks it stops the run instead of reaching every reader
    run.step("forecast contract", _call, "contracts", "require", "forecast_next_day.csv", out, required=True)
    run.step("write forecast", _write, out, required=True)
    run.note(model_used=model_used, model_trained_until=str(out["model_trained_until"].iloc[0]), price_gap_hours=int(gap_hours),
             hours=len(out), mean_forecast=round(float(out["forecast_eur_mwh"].mean()), 1),
             **({"backup_source_day": str(out["backup_source_day"].iloc[0])} if model_used == "naive" else {}))

    if model_used != "naive" and f is not None:
        if run.step("quarter-hour forecast", _quarters, out, f, day, skippable=False) is None:
            QUARTERS.unlink(missing_ok=True)
    else:
        QUARTERS.unlink(missing_ok=True)                  # never leave yesterday's quarters next to today's hours

    # live track record: only forecasts generated before gate closure count (src/track_record.py)
    run.step("live log", _call, "track_record", "append_forecast", out, clock.now(), skippable=False)
    run.step("live track record", _call, "track_record", "update", skippable=False)
    run.step("reliability target", _call, "slo", "update", skippable=False)    # 98 % on time, rolling 30 days (src/slo.py)
    # extras: never stop the forecast; skipped once the time budget is spent (src/steps.py)
    run.step("live alarm", _call, "live_alarm", "update")                 # pre-set rule: ok / watch / retest
    run.step("scorecard", _call, "scorecard", "update")                   # fixed windows with spike error (ADR-0001)
    run.step("live detail scores", _call, "live_scores", "update")        # per model and 15-minute
    run.step("live battery", _call, "live_battery", "update")             # schedules settled at published prices (ADR-0002)
    if not a.no_refresh:
        run.step("ENTSOG gas flows", _call, "entsog", "update", timeout_s=600)          # + revision log, not a model input
    if model_used != "naive" and X is not None:                                          # never published
        run.step("shadow forecasts", _call, "shadow", "run_daily", f, X, out, bundle, naive_day, timeout_s=900)
        run.step("shadow forecasts (ADR-0004)", _call, "shadow_adr0004", "run_daily", h, X, out, bundle, naive_day,
                 timeout_s=900)                                    # pooled training + hour-and-side band, never published
    if not a.no_refresh:
        run.step("outage snapshot", _call, "outages", "record_point_in_time", day, timeout_s=300)   # leak-free history
    # B2: rebuild yesterday's live features through the back-test path from the as-of record (report only). Last, because it
    # refits the wind/solar models (about a minute) and nothing of today's forecast depends on it.
    par = run.step("live/back-test parity", _call, "parity", "check", h_seen, day - pd.DateOffset(days=1), timeout_s=300)
    if par is not None and par.get("checked"):
        run.note(parity_differ=par["differ"], parity_days=par["days_checked"], parity_defects=par["defects"])

    manifest = run.finish()
    _github(manifest, models_changed=str(bool(registry.SAVED)).lower(), model_used=model_used, run_status=manifest["status"])
    log.info("forecast for %s written (%d hours, %s), mean %.1f EUR/MWh; %s", day.date(), len(out), model_used,
             out["forecast_eur_mwh"].mean(), summary(manifest))
    print(out[["time_local", "forecast_eur_mwh", "p10_eur_mwh", "p90_eur_mwh", "spike_probability"]]
          .round(1).to_string(index=False))
    return out


if __name__ == "__main__":
    main()
