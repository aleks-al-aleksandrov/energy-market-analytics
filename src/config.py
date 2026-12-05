"""Central project configuration: paths, zones, period, weather points, seeds."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]               # the code (and .env)
# EMA_HOME moves data, reports and models somewhere else (the end-to-end test, what-if runs); unset in production.
HOME = Path(os.environ["EMA_HOME"]).resolve() if os.environ.get("EMA_HOME") else ROOT
DATA_RAW = HOME / "data" / "raw"
DATA_PROCESSED = HOME / "data" / "processed"
REPORTS = HOME / "reports"
FIGURES = REPORTS / "figures"
MODELS_DIR = HOME / "models"
for _p in (DATA_RAW, DATA_PROCESSED, REPORTS, FIGURES, MODELS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

LOCAL_TZ = "Europe/Sofia"
SEED = 42

# --- Period -----------------------------------------------------------------
# History starts 2023-01-01 (local). End = start of today (local) -> last complete day.
START = pd.Timestamp("2023-01-01", tz=LOCAL_TZ)


def default_end() -> pd.Timestamp:
    from src import clock
    return clock.now(LOCAL_TZ).normalize()


# --- Bidding zones ----------------------------------------------------------
FOCUS_ZONE = "BG"
NEIGHBOUR_ZONES = ["RO", "GR", "HU"]
PRICE_ZONES = [FOCUS_ZONE] + NEIGHBOUR_ZONES
# Physical cross-border flows BG <-> neighbours (ENTSO-E country codes)
FLOW_NEIGHBOURS = ["RO", "GR", "RS", "MK", "TR"]
# Regional drivers (optional feature group "regional"): Germany sets the continental price level; the neighbours' own
# day-ahead load / wind / solar forecasts say how tight the coupled region will be. All are published before gate closure.
REGION_PRICE_ZONES = ["DE_LU"]
REGION_FORECAST_ZONES = ["RO", "GR", "HU", "DE_LU"]

# --- Weather points (Open-Meteo) --------------------------------------------
WEATHER_POINTS = {
    "sofia": (42.70, 23.32),        # demand centre
    "dobrich": (43.57, 27.83),      # NE coast, main wind cluster (Kaliakra)
    "stara_zagora": (42.42, 25.63), # sunny Thracian plain, solar cluster
}
WEATHER_VARS = ["temperature_2m", "wind_speed_100m", "shortwave_radiation", "cloud_cover"]

# --- Validation -------------------------------------------------------------
HOLDOUT_MONTHS = 3            # final test set, never used for tuning
FIRST_TEST_MONTH = "2024-07"  # first walk-forward test month (>= 12 months of training before)

# --- Price events -----------------------------------------------------------
SPIKE_QUANTILE = 0.95
# Spike-risk levels on the calibrated (unweighted) spike probability, shared by every page and the morning brief
# (docs/experiments/2026-12-spike-calibration.md): low < 10 % (up to twice the 5 % base rate), medium 10-30 %, high >= 30 %.
SPIKE_RISK_MEDIUM, SPIKE_RISK_HIGH = 0.10, 0.30


def spike_risk_level(p: float) -> str:
    return "high" if p >= SPIKE_RISK_HIGH else "medium" if p >= SPIKE_RISK_MEDIUM else "low"

