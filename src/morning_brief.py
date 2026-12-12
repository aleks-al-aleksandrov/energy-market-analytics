"""Morning summary of tomorrow's forecast, sent to the owner by the daily run (ADR-0002, item 2).

Reads only files the daily run has just written: reports/forecast_next_day.csv, live_alarm.json, live_track_record.csv and
live_battery.csv. Writes reports/morning_brief.md (GitHub issue comment) and reports/morning_brief.txt (Telegram, plain text).
Every number is computed from those files; nothing is asserted.

Usage: python -m src.morning_brief
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import config as C

log = logging.getLogger("morning_brief")
APP_URL = "https://energy-market-analytics-1.streamlit.app/"
STATUS = {"ok": "on track", "watch": "watch", "retest": "re-test"}


def _sign(x: float) -> str:
    return f"{x:+.0f}".replace("-", "−")


def _window(f: np.ndarray, n: int, cheapest: bool) -> int:
    means = np.convolve(f, np.ones(n) / n, mode="valid")
    return int(means.argmin() if cheapest else means.argmax())


def _span(hrs: list[str], i: int, n: int) -> str:
    end = (int(hrs[i + n - 1][:2]) + 1) % 24
    return f"{hrs[i]}–{end:02d}:00"


def compose(nd: pd.DataFrame, alarm: dict | None = None, track: pd.DataFrame | None = None,
            battery: dict | None = None, excluded: set[str] | None = None, run: dict | None = None,
            alerts: list[dict[str, str]] | None = None) -> list[tuple[str, str]]:
    """The brief as (label, text) lines. `track`: live_track_record rows; `battery`: src.live_battery.summary();
    `run`: this run's manifest (src/steps.py), mentioned only when something went wrong; `alerts`: src.alerts.check(),
    which lead the brief (the backup alert is left to the brief's own backup line)."""
    f = nd["forecast_eur_mwh"].to_numpy(float)
    hrs = nd["time_local"].astype(str).str[-5:].tolist()
    day = pd.Timestamp(str(nd["delivery_day"].iloc[0]))
    shown = [a for a in (alerts or []) if a["kind"] != "backup"]
    lines = [("id", f"{day:%Y-%m-%d}"), ("title", f"BG day-ahead · delivery {day:%a %d %b %Y}"
                                                 + (f" · {len(shown)} alert{'s' if len(shown) > 1 else ''}" if shown else ""))]
    lines += [("Alert", a["text"]) for a in shown]
    peak = f[7:19] if len(f) >= 19 else f
    lines.append(("Tomorrow", f"base €{f.mean():.0f}/MWh (80 % band €{nd['p10_eur_mwh'].mean():.0f}–{nd['p90_eur_mwh'].mean():.0f}) · "
                              f"peak 08–20 €{peak.mean():.0f} · high €{f.max():.0f} at {hrs[int(f.argmax())]} · low €{f.min():.0f} at {hrs[int(f.argmin())]}"))
    if len(f) >= 3:
        c, d = _window(f, 3, True), _window(f, 3, False)
        lines.append(("Cheapest / dearest 3 h", f"{_span(hrs, c, 3)} (€{f[c:c + 3].mean():.0f}) · {_span(hrs, d, 3)} (€{f[d:d + 3].mean():.0f})"))
    used = str(nd["model_used"].iloc[0]) if "model_used" in nd else "ensemble"
    if used == "naive":                                # backup chain (src/fallback.py): say so first
        src_day = str(nd["backup_source_day"].iloc[0]) if "backup_source_day" in nd else "the newest complete day"
        lines.append(("Backup forecast", f"the models could not run, so this copies the BG prices of {src_day} hour by hour "
                                         "(band from that rule's own recent errors)"))
    elif used != "ensemble":
        lines.append(("Model", f"{used} alone: the adaptive ensemble failed on this run"))
    spike = pd.to_numeric(nd["spike_probability"], errors="coerce")
    if spike.notna().any():
        sp = float(spike.max())
        level = C.spike_risk_level(sp)
        lines.append(("Spike risk", f"{level} ({100 * sp:.0f}% in the riskiest hour, {hrs[int(spike.fillna(-1).to_numpy().argmax())]})"))
    else:
        lines.append(("Spike risk", "not available with the backup forecast"))
    gap = int(pd.to_numeric(nd.get("price_gap_hours", pd.Series([0])), errors="coerce").fillna(0).max())
    if gap > 0:
        lines.append(("Data gap", f"{gap} of the last 72 hourly prices were missing when this ran; treat it with extra caution"))
    if alarm and alarm.get("status") in STATUS:
        lines.append(("Confidence", f"{STATUS[alarm['status']]}: live skill {_sign(100 * alarm['skill'])}% vs naive over {alarm['days']} days "
                                    f"(back-test {100 * alarm['backtest_skill']:.0f}%), band held {100 * alarm['coverage']:.0f}% of hours (target 80 %)"))
    if track is not None and len(track):
        t = track[~track["delivery_day"].astype(str).isin(excluded or set())].sort_values("delivery_day")
        if len(t):
            r = t.iloc[-1]
            verdict = "closer than" if r["mae_model"] < r["mae_naive"] else "further than"
            lines.append(("Last scored day", f"{pd.Timestamp(str(r['delivery_day'])):%a %d %b}: error €{r['mae_model']:.0f} vs naive €{r['mae_naive']:.0f} "
                                             f"({verdict} naive), forecast {'too low' if r['bias'] > 0 else 'too high'} by €{abs(r['bias']):.0f} on average"))
    if battery:
        lines.append(("Battery on live forecasts", f"€{battery['forecast_eur']:,.0f} per MW over {battery['days']} days = "
                                                   f"{100 * battery['capture']:.0f}% of perfect foresight (naive schedule €{battery['naive_eur']:,.0f})"))
    if run and run.get("status") not in (None, "ok") and str(run.get("delivery_day")) == f"{day:%Y-%m-%d}":
        from src.steps import summary
        lines.append(("Run", f"{run['status']}: {summary(run)}"))
    gen = str(nd["generated_at"].iloc[0]) if "generated_at" in nd else ""
    trained = str(nd["model_trained_until"].iloc[0]) if "model_trained_until" in nd else ""
    lines.append(("footer", f"Generated {gen} (local) · model trained until {trained} · not trading advice"))
    return lines


def to_markdown(lines: list[tuple[str, str]]) -> str:
    out = []
    for k, v in lines:
        if k == "id":                                   # hidden marker: the workflow posts one brief per delivery day
            out.append(f"<!-- brief:{v} -->")
        else:
            out.append(f"### {v}" if k == "title" else f"<sub>{v} · [open the dashboard]({APP_URL})</sub>" if k == "footer" else f"- **{k}:** {v}")
    return "\n".join(out) + "\n"


def to_text(lines: list[tuple[str, str]]) -> str:
    out = []
    for k, v in lines:
        if k != "id":
            out.append(v if k == "title" else f"{v}\n{APP_URL}" if k == "footer" else f"• {k}: {v}")
    return "\n".join(out) + "\n"


def main() -> list[tuple[str, str]] | None:
    nd_p = C.REPORTS / "forecast_next_day.csv"
    if not nd_p.exists():
        log.warning("no forecast_next_day.csv: nothing to send")
        return None
    nd = pd.read_csv(nd_p)
    rd = lambda name: json.loads((C.REPORTS / name).read_text()) if (C.REPORTS / name).exists() else None   # noqa: E731
    alarm = rd("live_alarm.json")
    track = pd.read_csv(C.REPORTS / "live_track_record.csv") if (C.REPORTS / "live_track_record.csv").exists() else None
    battery, excluded = None, set((alarm or {}).get("excluded_days", []))
    fl_p, lb_p = C.REPORTS / "forecast_log.csv", C.REPORTS / "live_battery.csv"
    if fl_p.exists():
        from src.live_battery import excluded_days
        excluded |= excluded_days(pd.read_csv(fl_p, usecols=lambda c: c in ("delivery_day", "price_gap_hours")), alarm)
    if lb_p.exists():
        from src.live_battery import summary
        battery = summary(pd.read_csv(lb_p))
    from src import alerts, steps
    lines = compose(nd, alarm, track, battery, excluded, run=steps.read(), alerts=alerts.run(nd))
    (C.REPORTS / "morning_brief.md").write_text(to_markdown(lines), encoding="utf-8")
    (C.REPORTS / "morning_brief.txt").write_text(to_text(lines), encoding="utf-8")
    print(to_text(lines))
    return lines


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from src.steps import as_step
    as_step("morning_brief", main)
