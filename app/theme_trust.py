"""Trust signals: the model notice, the live-record strip and the confidence banner.

Part of the design system in theme.py, which re-exports every name here: pages call T.<name>. Import
theme, not this module, so the palette and the session state are set up first."""
from __future__ import annotations

import pandas as pd
import streamlit as st
import theme as T
from i18n import tr

from data import live_record, load_json


def model_notice(nd: pd.DataFrame | None) -> None:
    """Say so when the published forecast came from the backup chain (src/fallback.py) instead of the adaptive ensemble."""
    if nd is None or "model_used" not in nd or not len(nd):
        return
    used = str(nd["model_used"].iloc[0])
    if used == "naive":
        src = str(nd["backup_source_day"].iloc[0]) if "backup_source_day" in nd else "the newest complete day"
        st.warning(f"Backup forecast: the models could not run, so this copies the BG prices of {src} hour by hour. "
                   "No spike risk is shown for it.")
    elif used == "lightgbm":
        st.info("This forecast comes from LightGBM alone: the adaptive ensemble failed on this run.")


def excluded_note(rec: dict) -> str:
    n = len(rec.get("excluded", []))
    return "" if not n else (f"{n} day left out of the live scores: the forecast ran with missing input prices." if n == 1
                             else f"{n} days left out of the live scores: the forecasts ran with missing input prices.")


def _pct(x: float) -> str:
    return f"{x:+.0f}%".replace("-", "−")


def trust_strip() -> None:
    """Two tiles next to tomorrow's forecast: the pre-set live alarm (src/live_alarm.py) and the last scored live day.

    Both read the same files as the live track record, so the numbers match the rest of the dashboard."""
    al, live = load_json("live_alarm.json") or {}, live_record()
    status = al.get("status")
    if status not in ("ok", "watch", "retest") and not live:
        return
    T._bump_card()
    with st.container(key=f"trust_{T._card_n}"):
        k = st.columns(2)
    if status in ("ok", "watch", "retest"):
        icon, word, color = {"ok": ("✓", "On track", T.P.STATUS["good"]), "watch": ("!", "Watch", T.P.STATUS["warning"]),
                             "retest": ("✕", "Re-test", T.P.STATUS["critical"])}[status]
        bts = f"{100 * al['backtest_skill']:.0f}%" if al.get("backtest_skill") is not None else "—"
        facts = (tr(f"Live skill {_pct(100 * al['skill'])} vs naive over {al['days']} days (back-test {bts}).") + " "
                 + tr(f"The band held {100 * al['coverage']:.0f}% of hours (target 80 %)."))
        advice = {"ok": "Live errors are in line with the back-test.",
                  "watch": "Use the band with care: it has been too narrow lately.",
                  "retest": "Treat the band as too narrow and the point forecast as a rough guide; a re-test is under way."}[status]
        T.kpi(k[0], "Confidence · live check", f"<span class='status-ic' style='color:{color};-webkit-text-fill-color:{color}' aria-hidden='true'>{icon}</span> {tr(word)}",
            f"{facts} {tr(advice)}", help="A rule fixed on 2 Dec 2026, before it was computed on live data. Details in the live track record.")
    if live:
        last = live["frame"].sort_values("delivery_day").iloc[-1]
        m, n = float(last["mae_model"]), float(last["mae_naive"])
        b = float(last["bias"])
        verdict = tr("closer to the price than the naive baseline") if m < n else tr("further from the price than the naive baseline")
        side = tr(f"forecast €{abs(b):.0f} too low on average") if b > 0 else tr(f"forecast €{abs(b):.0f} too high on average")
        sub = (f"{tr(f'naive €{n:.1f}')} · {verdict} · {side} · "
               + tr(f"band held {100 * float(last['coverage_10_90']):.0f}% of hours"))
        T.kpi(k[1], tr(f"Last scored day · {pd.Timestamp(last['delivery_day']):%a %d %b}"), T.fmt_eur(m), sub,
            delta=T.delta_chip(100 * (m - n) / n, "% vs naive", good_when_up=False),
            spark=live["frame"].sort_values("delivery_day")["mae_model"].tail(14).to_numpy(),
            help="Mean absolute error of the live forecast on the most recent delivery day with published prices. The sparkline shows the last 14 scored days.")


def confidence() -> str:
    """'ok', 'watch', 'retest', or '' when the live check has not run yet."""
    s = (load_json("live_alarm.json") or {}).get("status")
    return s if s in ("ok", "watch", "retest") else ""


def confidence_banner() -> None:
    """One line at the top of every page that shows tomorrow's forecast, when the live check says watch or re-test.

    On a good day nothing is shown; the details stay in the trust tiles and the live track record."""
    al = load_json("live_alarm.json") or {}
    status = confidence()
    if status not in ("watch", "retest"):
        return
    cov = f"{100 * al['coverage']:.0f}%" if al.get("coverage") is not None else "—"
    if status == "retest":
        msg = tr(f"<b>Low confidence.</b> The live check says re-test: the 10–90% band held {cov} of hours lately (target 80%). "
                 "Read the forecast as a rough guide and the band as too narrow.")
    else:
        msg = tr(f"<b>Use with care.</b> The live check says watch: the 10–90% band held {cov} of hours lately (target 80%).")
    T.takeaway(msg + f" <a href='forecast#live' target='_self'>{tr('Live track record')}</a>", "warning")
