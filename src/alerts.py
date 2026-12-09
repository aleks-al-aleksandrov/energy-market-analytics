"""Alerts on conditions (H1): what in tomorrow's forecast deserves attention before the auction?

    spike      the riskiest hour's spike probability is at or above SPIKE_RISK_HIGH (30 %)
    above      the 80 % band reaches a price you set (repository variable ALERT_PRICE_ABOVE, EUR/MWh)
    below      the band reaches down to a price you set (ALERT_PRICE_BELOW), e.g. a charging level
    backup     the published forecast is not the ensemble (a backup or a single model)

The alerts lead the morning brief (the same issue comment and Telegram message, src/morning_brief.py), so a quiet day
stays one message and an alert never arrives without its context. reports/alerts.json records the day's alerts and
thresholds on the runner (the brief runs after the forecast is committed, so it is not published). Thresholds are optional:
set them under Settings > Secrets and variables > Actions > Variables; without them only `spike` and `backup` can fire.

Usage: called by src.morning_brief; `python -m src.alerts` prints today's alerts.
"""
from __future__ import annotations

import json
import logging
import os

import pandas as pd

from src import config as C

log = logging.getLogger("alerts")


def _threshold(name: str) -> float | None:
    raw = (os.environ.get(name) or "").strip()
    try:
        return float(raw) if raw else None
    except ValueError:
        log.warning("%s=%r is not a number: ignored", name, raw)
        return None


def _runs(hours: list[int]) -> str:
    """Delivery periods by their Sofia start hour, in delivery order, merged into ranges: [16, 17, 18, 22] -> '16–19, 22–23';
    a run over midnight stays one range ([22, 23, 0] -> '22–01')."""
    out: list[list[int]] = []
    for h in dict.fromkeys(hours):
        if out and (out[-1][1] + 1) % 24 == h:
            out[-1][1] = h
        else:
            out.append([h, h])
    return ", ".join(f"{a:02d}–{(b + 1) % 24:02d}" for a, b in out)


def check(nd: pd.DataFrame, price_above: float | None = None, price_below: float | None = None) -> list[dict[str, str]]:
    """The alerts for the forecast in `nd` (reports/forecast_next_day.csv), most important first."""
    hours = nd["time_local"].astype(str).str[11:13].astype(int).tolist()
    f = pd.to_numeric(nd["forecast_eur_mwh"], errors="coerce")
    lo, hi = pd.to_numeric(nd["p10_eur_mwh"], errors="coerce"), pd.to_numeric(nd["p90_eur_mwh"], errors="coerce")
    out = []
    used = str(nd["model_used"].iloc[0]) if "model_used" in nd else "ensemble"
    if used != "ensemble":
        out.append({"kind": "backup", "text": f"the published forecast is the {used} backup, not the ensemble: trust it less"})
    sp = pd.to_numeric(nd["spike_probability"], errors="coerce") if "spike_probability" in nd else pd.Series(dtype=float)
    if sp.notna().any() and sp.max() >= C.SPIKE_RISK_HIGH:
        top = [h for h, p in zip(hours, sp) if p >= C.SPIKE_RISK_HIGH]
        out.append({"kind": "spike", "text": f"high spike risk, {100 * sp.max():.0f}% in the riskiest hour; at or above "
                                             f"{100 * C.SPIKE_RISK_HIGH:.0f}% in {_runs(top)}"})
    if price_above is not None and (hi >= price_above).any():
        band = [h for h, v in zip(hours, hi) if v >= price_above]
        point = [h for h, v in zip(hours, f) if v >= price_above]
        out.append({"kind": "above", "text": f"the 80 % band reaches €{price_above:.0f}/MWh in {_runs(band)}"
                                             + (f"; the forecast itself is above it in {_runs(point)}" if point else "")})
    if price_below is not None and (lo <= price_below).any():
        band = [h for h, v in zip(hours, lo) if v <= price_below]
        point = [h for h, v in zip(hours, f) if v <= price_below]
        out.append({"kind": "below", "text": f"the 80 % band reaches down to €{price_below:.0f}/MWh in {_runs(band)}"
                                             + (f"; the forecast itself is below it in {_runs(point)}" if point else "")})
    return out


def run(nd: pd.DataFrame | None = None) -> list[dict[str, str]]:
    """Today's alerts with the thresholds from the environment; writes reports/alerts.json."""
    if nd is None:
        p = C.REPORTS / "forecast_next_day.csv"
        if not p.exists():
            return []
        nd = pd.read_csv(p)
    above, below = _threshold("ALERT_PRICE_ABOVE"), _threshold("ALERT_PRICE_BELOW")
    alerts = check(nd, above, below)
    (C.REPORTS / "alerts.json").write_text(json.dumps({
        "delivery_day": str(nd["delivery_day"].iloc[0]), "thresholds": {"price_above": above, "price_below": below,
                                                                         "spike_probability": C.SPIKE_RISK_HIGH},
        "alerts": alerts}, indent=2), encoding="utf-8")
    for a in alerts:
        log.warning("alert (%s): %s", a["kind"], a["text"])
    return alerts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for a in run():
        print(f"{a['kind']}: {a['text']}")
