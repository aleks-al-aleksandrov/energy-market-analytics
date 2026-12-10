"""Rows of other bidding zones in the Bulgarian feature layout, for pooled training.

Built for docs/experiments/2026-12-pooled-regional.md (the study imports them from here) and used live by the
pool3 shadow (src/shadow_adr0004.py, docs/experiments/2026-12-shadow-adr0004.md). Moved unchanged from the study.
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from src import config as C
from src.features import TARGET, build_features, feature_columns

FLAGS = ["zone_RO", "zone_HU"]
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
