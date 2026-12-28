"""End to end (ADR-0003 #4): the real daily forecast on synthetic data, in a temporary data home.

Synthetic raw files (prices of BG and the three neighbours, BG load / wind / solar forecasts, weather forecasts) from
2023-01-01 are written in the raw cache's own layout; a small bundle is trained with the production model factories and
saved through the registry; then `python -m src.predict_next_day --no-refresh` runs in a subprocess with EMA_HOME pointing
at the temporary home and EMA_NOW fixing the clock. The real reports/ and models/ are never touched.

The clock is 10:30 UTC on D-1: before gate closure (11:00 UTC), so the forecast is live, but past the time budget
(10:00 UTC), so the extra steps are skipped and the test stays quick.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DAY = "2026-12-08"
NOW = "2026-12-07T10:30:00Z"
# BG's wind and solar forecasts start here, everything else in 2023: every run refits a wind and a solar model per month of
# their history after the first six (src/res_proxy.py), which was most of a test's time. Eleven months leave five of each, the
# delivery month and the October clock change among them; the monthly refit itself is tested in tests/test_res_proxy.py.
FIRST_WIND_SOLAR = pd.Timestamp("2026-01-31 23:00", tz="UTC")     # 1 February, Brussels time
LAST_PRICE = pd.Timestamp("2026-12-07 23:00", tz="UTC")       # prices published through the end of D-1 (Brussels)
LAST_FORECAST = pd.Timestamp("2026-12-08 23:00", tz="UTC")    # TSO and weather forecasts cover D

BUILD_BUNDLE = """
import pandas as pd
from src import registry
from src.clean import build_hourly
from src.features import TARGET, build_features, feature_columns
from src.ml_plus import fit_spike_model
from src.models import LevelAdjusted, make_lgbm, make_ridge
wrap = lambda m: m
h, _, _ = build_hourly(end=pd.Timestamp("2026-12-07 23:00", tz="UTC"))
f = build_features(h)
feats = [c for c in feature_columns() if c in f]
ok = f[TARGET].notna()
small = {"n_estimators": 25, "n_jobs": 1}
models = {"point": wrap(make_lgbm(small)).fit(f.loc[ok, feats], f.loc[ok, TARGET])}
for q in (0.1, 0.9):
    models[f"q{int(q * 100)}"] = wrap(make_lgbm(small, objective="quantile", alpha=q)).fit(f.loc[ok, feats], f.loc[ok, TARGET])
models["spike"], excess = fit_spike_model(f[ok], feats)
models["level"] = LevelAdjusted(make_lgbm(small)).fit(f.loc[ok, feats], f.loc[ok, TARGET])
models["ridge"] = make_ridge(feats).fit(f.loc[ok, feats], f.loc[ok, TARGET])
registry.save_bundle({"models": models, "features": feats, "spike_threshold_eur": 250.0, "spike_excess_threshold_eur": excess,
                      "trained_until": str(f.loc[ok, "delivery_day"].max().date())}, schema_version=registry.SCHEMA)
"""


def _write(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def _raw(home: Path) -> None:
    rng = np.random.default_rng(0)
    idx = pd.date_range(pd.Timestamp("2022-12-31 22:00", tz="UTC"), LAST_FORECAST, freq="1h", inclusive="left")
    local = idx.tz_convert("Europe/Sofia")
    hour, dow = local.hour.to_numpy(), local.day_of_week.to_numpy()
    load = 4500 + 900 * np.sin((hour - 6) / 24 * 2 * np.pi) - 300 * (dow >= 5) + rng.normal(0, 80, len(idx))
    solar = np.clip(1500 * np.sin((hour - 6) / 12 * np.pi), 0, None) * rng.uniform(0.5, 1.0, len(idx))
    wind = 300 + 250 * np.abs(np.sin(np.arange(len(idx)) / 37)) + rng.normal(0, 20, len(idx))
    resid = load - solar - wind
    price = 40 + 0.025 * resid + rng.normal(0, 8, len(idx))
    published = idx < LAST_PRICE
    for zone, shift in (("BG", 0), ("RO", 3), ("GR", 8), ("HU", 5)):
        s = pd.DataFrame({"price": price[published] + shift + rng.normal(0, 4, published.sum())}, index=idx[published])
        _write(home / "data/raw/entsoe/prices" / f"{zone}_all.parquet", s)
    _write(home / "data/raw/entsoe/load_forecast/BG_all.parquet", pd.DataFrame({"Forecasted Load": load}, index=idx))
    _write(home / "data/raw/entsoe/wind_solar_forecast/BG_all.parquet",
           pd.DataFrame({"Solar": solar, "Wind Onshore": wind}, index=idx)[FIRST_WIND_SOLAR:])
    for zone, scale in (("RO", 1.6), ("HU", 1.3)):       # the neighbours' TSO forecasts: pooled training (ADR-0004 shadow)
        _write(home / f"data/raw/entsoe/load_forecast/{zone}_all.parquet", pd.DataFrame({"Forecasted Load": scale * load}, index=idx))
        _write(home / f"data/raw/entsoe/wind_solar_forecast/{zone}_all.parquet",
               pd.DataFrame({"Solar": scale * solar, "Wind Onshore": scale * wind}, index=idx))
    for name in ("sofia", "dobrich", "stara_zagora"):
        w = pd.DataFrame({"temperature_2m": 10 + 8 * np.sin((hour - 9) / 24 * 2 * np.pi), "wind_speed_100m": wind / 60,
                          "shortwave_radiation": solar / 3, "cloud_cover": rng.uniform(0, 100, len(idx))}, index=idx)
        _write(home / "data/raw/openmeteo/weather_fc_d1" / f"{name}_all.parquet", w)


def _run(home: Path, *module_args: str, code: str | None = None, now: str = NOW) -> subprocess.CompletedProcess:
    # one thread each: pytest runs several of these at once, and on CI's two cores two threads per process made them 1.7 times
    # slower for the same forecast (LightGBM takes its count from joblib, which reads LOKY_MAX_CPU_COUNT)
    threads = {"LOKY_MAX_CPU_COUNT": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    env = {**os.environ, "EMA_HOME": str(home), "EMA_NOW": now, "PYTHONHASHSEED": "0", **threads}
    for k in ("GITHUB_ACTIONS", "GITHUB_RUN_ID", "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
        env.pop(k, None)
    cmd = [sys.executable, "-c", code] if code else [sys.executable, "-m", *module_args]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-6000:]
    return r


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    home = tmp_path_factory.mktemp("ema_home")
    _raw(home)
    _run(home, code=BUILD_BUNDLE)
    return home


@pytest.fixture
def home(built, tmp_path):
    h = tmp_path / "home"
    shutil.copytree(built, h)
    return h


def _manifest(home: Path) -> dict:
    return json.loads((home / "reports/run_manifest.json").read_text())


def _steps(home: Path) -> dict:
    return {s["name"]: s for p in _manifest(home)["parts"] for s in p["steps"]}


@pytest.mark.slow                 # a full forecast run (F7)
def test_the_daily_forecast_runs_end_to_end(home):
    _run(home, "src.predict_next_day", "--no-refresh")
    fc = pd.read_csv(home / "reports/forecast_next_day.csv")
    assert len(fc) == 24 and set(fc["delivery_day"]) == {DAY} and set(fc["model_used"]) == {"ensemble"}
    assert (fc["p10_eur_mwh"] <= fc["forecast_eur_mwh"]).all() and (fc["forecast_eur_mwh"] <= fc["p90_eur_mwh"]).all()
    assert fc["spike_probability"].between(0, 1).all() and fc["forecast_eur_mwh"].between(-100, 400).all()
    log = pd.read_csv(home / "reports/forecast_log.csv")
    assert log["is_live"].astype(str).str.lower().eq("true").all() and len(log) == 24 and set(log["model_used"]) == {"ensemble"}
    m, s = _manifest(home), _steps(home)
    assert m["status"] == "ok" and m["delivery_day"] == DAY
    assert s["model forecast"]["status"] == "ok" and s["forecast contract"]["status"] == "ok"
    assert s["live alarm"]["status"] == "skipped" and "time budget" in s["live alarm"]["detail"]["reason"]
    assert "ENTSOG gas flows" not in s                               # network-only steps are not even attempted
    assert json.loads((home / "reports/slo.json").read_text())["met"] == 1
    assert pd.read_csv(home / "reports/source_quality.csv")["status"].eq("ok").all()
    assert not (ROOT / "reports" / "run_manifest.json").exists() or _manifest(ROOT) != m        # the real reports untouched


def test_a_missing_model_publishes_the_labelled_backup(home):
    (home / "models/final_models.joblib").unlink()
    _run(home, "src.predict_next_day", "--no-refresh")
    fc = pd.read_csv(home / "reports/forecast_next_day.csv")
    assert set(fc["model_used"]) == {"naive"} and len(fc) == 24 and fc["spike_probability"].isna().all()
    assert set(fc["backup_source_day"]) == {"2026-12-07"}               # D-1, the newest complete day
    s = _steps(home)
    assert s["load models"]["status"] == "failed" and s["load models"]["error_type"] == "FileNotFoundError"
    assert s["backup forecast (naive)"]["status"] == "ok" and _manifest(home)["status"] == "degraded"
    assert not (home / "reports/forecast_next_day_15min.csv").exists()


def test_a_model_file_that_git_does_not_know_is_never_loaded(home):
    bundle = home / "models/final_models.joblib"
    bundle.write_bytes(bundle.read_bytes() + b"\0")                    # any change, e.g. a poisoned cache
    _run(home, "src.predict_next_day", "--no-refresh")
    assert set(pd.read_csv(home / "reports/forecast_next_day.csv")["model_used"]) == {"naive"}
    assert _steps(home)["load models"]["error_type"] == "IntegrityError"


@pytest.mark.slow                 # a full forecast run (F7)
def test_the_same_inputs_give_the_same_forecast(home, tmp_path):
    """Determinism (ADR-0003 #24): two runs on identical inputs publish identical numbers."""
    other = tmp_path / "again"
    shutil.copytree(home, other)
    _run(home, "src.predict_next_day", "--no-refresh")
    _run(other, "src.predict_next_day", "--no-refresh")
    cols = ["forecast_eur_mwh", "p10_eur_mwh", "p90_eur_mwh", "spike_probability"]
    a = pd.read_csv(home / "reports/forecast_next_day.csv")[cols]
    b = pd.read_csv(other / "reports/forecast_next_day.csv")[cols]
    pd.testing.assert_frame_equal(a, b)


EARLY = "2026-12-07T05:00:00Z"        # before the last chance (08:30 UTC in winter), like the Monday 03:00 retrain


def _drop_load_forecast_for_d(home: Path) -> None:
    p = home / "data/raw/entsoe/load_forecast/BG_all.parquet"
    lf = pd.read_parquet(p)
    lf[lf.index < pd.Timestamp("2026-12-07 22:00", tz="UTC")].to_parquet(p)       # not published yet for D


def test_an_early_run_without_the_load_forecast_publishes_nothing_and_waits(home):
    _drop_load_forecast_for_d(home)
    _run(home, "src.predict_next_day", "--no-refresh", now=EARLY)
    assert not (home / "reports/forecast_next_day.csv").exists() and not (home / "reports/forecast_log.csv").exists()
    m = _manifest(home)
    assert m["status"] == "ok" and "load forecast" in m["parts"][-1]["facts"]["waiting"]
    assert "model forecast" not in _steps(home)


@pytest.mark.slow                 # a full forecast run (F7)
def test_a_manual_early_run_can_publish_without_the_load_forecast(home):
    _drop_load_forecast_for_d(home)
    _run(home, "src.predict_next_day", "--no-refresh", "--no-wait", now=EARLY)
    assert len(pd.read_csv(home / "reports/forecast_next_day.csv")) == 24


@pytest.mark.slow                 # a full forecast run (F7)
def test_an_early_run_with_the_load_forecast_publishes(home):
    _run(home, "src.predict_next_day", "--no-refresh", now=EARLY)
    assert len(pd.read_csv(home / "reports/forecast_log.csv")) == 24


@pytest.mark.slow                 # a full forecast run (F7)
def test_from_the_last_chance_a_run_publishes_even_without_the_load_forecast(home):
    _drop_load_forecast_for_d(home)
    _run(home, "src.predict_next_day", "--no-refresh")                              # 10:30 UTC
    assert len(pd.read_csv(home / "reports/forecast_log.csv")) == 24


LATE = "2026-12-07T13:00:00Z"         # after gate closure for D (11:00 UTC), like the Monday retrain GitHub started 10 h late


@pytest.mark.slow                 # a full forecast run (F7)
def test_a_run_after_gate_closure_forecasts_the_next_auction_and_leaves_tomorrows_forecast(home):
    _run(home, "src.predict_next_day", "--no-refresh")                              # 10:30 UTC: the live forecast for D
    before = pd.read_csv(home / "reports/forecast_next_day.csv")
    _run(home, "src.predict_next_day", "--no-refresh", now=LATE)                    # D+1: its load forecast is not out yet
    m = _manifest(home)
    assert m["delivery_day"] == "2026-12-09" and "load forecast" in m["parts"][-1]["facts"]["waiting"]
    pd.testing.assert_frame_equal(pd.read_csv(home / "reports/forecast_next_day.csv"), before)


@pytest.mark.slow                 # two full forecast runs
def test_the_next_days_run_checks_the_live_features_and_every_report_is_published(home):
    before = {p for p in (home / "reports").rglob("*") if p.is_file()}
    _run(home, "src.predict_next_day", "--no-refresh")                                                    # D: records its inputs
    other = pd.read_parquet(home / f"reports/vintage/{DAY}.parquet")              # B1: the other inputs as the run saw them
    assert other["series"].str.startswith("wfc_").any() and other["seen_at_utc"].nunique() == 1
    _run(home, "src.predict_next_day", "--no-refresh", "--no-wait", now="2026-12-08T08:00:00Z")           # D+1: checks D
    # B2: rebuilt from the as-of record, the features the first run fed the model are the same, hour by hour
    live = pd.read_csv(home / "reports/live_features.csv")
    assert (live["delivery_day"] == DAY).sum() == 24 and live.shape[1] > 20
    assert _steps(home)["live/back-test parity"]["status"] == "ok", _steps(home)["live/back-test parity"]
    facts, parity = _manifest(home)["parts"][-1]["facts"], pd.read_csv(home / "reports/parity.csv")
    assert (facts["parity_differ"], facts["parity_days"]) == (0, 1), parity.to_string()
    assert parity[["delivery_day", "feature", "hours"]].values.tolist() == [[DAY, "(none)", 24]]
    # the runner starts from the repository: a report the workflow does not commit is gone the next day, without an error
    workflow = (ROOT / ".github/workflows/next_day_forecast.yml").read_text(encoding="utf-8")
    written = {p.relative_to(home).as_posix() for p in (home / "reports").rglob("*") if p.is_file() and p not in before}
    assert {"reports/live_features.csv", "reports/parity.csv", "reports/shadow_log_adr0004.csv"} <= written      # the extras ran
    missing = {p for p in written if p not in workflow and p.rsplit("/", 1)[0] not in ("reports/vintage", "reports/api")}
    assert not missing, f"written by the daily run but never committed: {sorted(missing)}"


@pytest.mark.slow                 # a full run with the extra steps (before the time budget)
def test_the_adr0004_shadow_logs_both_candidates_and_never_changes_the_forecast(home):
    _run(home, "src.predict_next_day", "--no-refresh", now="2026-12-07T08:00:00Z")
    s = _steps(home)
    assert s["shadow forecasts (ADR-0004)"]["status"] == "ok", json.dumps(s["shadow forecasts (ADR-0004)"])[-1500:]
    lg = pd.read_csv(home / "reports/shadow_log_adr0004.csv")
    assert len(lg) == 24 and set(lg["delivery_day"]) == {DAY} and lg["is_live"].astype(str).str.lower().eq("true").all()
    assert lg[["lgbm", "pool3", "p10", "p90"]].notna().all().all()
    fc = pd.read_csv(home / "reports/forecast_next_day.csv")
    assert np.allclose(lg["p10"], fc["p10_eur_mwh"]) and np.allclose(lg["lgbm"], fc["forecast_lgbm_eur_mwh"])
    assert json.loads((home / "reports/shadow_summary_adr0004.json").read_text())["counted_days"] == 0
