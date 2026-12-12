"""Tables, legends and downloads: the HTML table, number formats, CSV and Excel buttons.

Part of the design system in theme.py, which re-exports every name here: pages call T.<name>. Import
theme, not this module, so the palette and the session state are set up first."""
from __future__ import annotations

import html
import io
import os
import re

import numpy as np
import pandas as pd
import streamlit as st
from i18n import tr


def legend_html(items: list[tuple[str, str]], kind: str = "line") -> str:
    return "".join(f"<span class='lg'><i class='{kind}' style='background:{c}'></i>{html.escape(tr(n))}</span>" for n, c in items)


class Fmt:
    """A table format given as a function, for table_html's fmt (which calls .format(v))."""

    def __init__(self, f):
        self.format = f


# p-values in words-first form (J10): the exact tiny number (6.14e-31) means nothing to a reader; below 0.001 is all it says
P_VALUE = Fmt(lambda v: "< 0.001" if v < 0.001 else f"{v:.3f}")


def table_html(df: pd.DataFrame, fmt: dict | None = None, bars: dict | None = None, highlight: str | None = None,
               badges: dict | None = None) -> None:
    fmt, bars, badges = fmt or {}, bars or {}, badges or {}
    cols = list(df.columns)
    head = f"<th scope='col'>{html.escape(str(df.index.name or ''))}</th>" + "".join(f"<th scope='col'>{html.escape(tr(str(c)))}</th>" for c in cols)
    rng = {}
    for c in bars:
        v = pd.to_numeric(df[c], errors="coerce")
        rng[c] = (np.nanmin(v), np.nanmax(v))
    rows = []
    for idx, r in df.iterrows():
        tds = [f"<th scope='row' class='rowh'>{html.escape(str(idx))}</th>"]
        for c in cols:
            v = r[c]
            if c in badges:
                txt, kind = badges[c](v)
                tds.append(f"<td><span class='tbadge {kind}'>{txt}</span></td>")
                continue
            isnum = isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
            s = "—" if (v is None or (isinstance(v, float) and not np.isfinite(v))) else (fmt[c].format(v) if c in fmt else html.escape(str(v)))
            if isnum and s.startswith("-"):
                s = "−" + s[1:]                                    # typographic minus, like fmt_eur
            if c in bars and isnum and np.isfinite(v):
                lo, hi = rng[c]
                pct = 100 * (v - min(lo, 0)) / ((hi - min(lo, 0)) or 1)
                tds.append(f"<td class='num'><div class='dbar'><span style='width:{pct:.0f}%;background:{bars[c]}'></span><em>{s}</em></div></td>")
            else:
                tds.append(f"<td class='{'num' if isnum or c in fmt else ''}'>{s}</td>")
        cls = " class='hl'" if highlight is not None and str(idx) == str(highlight) else ""
        rows.append(f"<tr{cls}>{''.join(tds)}</tr>")
    st.markdown(f"<div class='tbl-wrap{' tall' if len(rows) > 12 else ''}' role='region' tabindex='0' aria-label='{tr('data table')}'><table class='tbl'><thead><tr>{head}</tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table></div>", unsafe_allow_html=True)


def missing(name: str) -> None:
    """Empty state for visitors: what is missing and when it comes, without developer commands (those are in the README).

    A page passes names such as "Next-day forecast (python -m src.predict_next_day)"; the command in brackets is dropped."""
    name = re.sub(r"\s*\((?:python|reports/)[^)]*\)", "", name)
    st.markdown(f"<div class='empty' role='status'><div class='empty-icon' aria-hidden='true'>◌</div><div><b>{tr(name)}</b> {tr('is not available yet.')}<br>"
                f"<span>{tr('It appears after the next daily run of the pipeline.')}</span></div></div>", unsafe_allow_html=True)


def downloads_allowed() -> bool:
    """CSV downloads can be switched off ([protect] downloads = false in the secrets, or EMA_PROTECT_DOWNLOADS=0)."""
    raw = os.getenv("EMA_PROTECT_DOWNLOADS")
    if raw is None:
        try:
            raw = st.secrets.get("protect", {}).get("downloads")
        except Exception:                                    # no secrets file locally
            raw = None
    return True if raw is None else str(raw).strip().lower() in ("1", "true", "yes", "on")


def download(df: pd.DataFrame, name: str, label: str = "Download CSV", key: str | None = None) -> None:
    if not downloads_allowed():
        return
    st.download_button(label, df.to_csv(index=True).encode("utf-8"), file_name=f"{name}.csv", mime="text/csv",
                       key=key or f"dlb_{name}", icon=":material/download:")


def excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """One workbook, one sheet per frame (sheet names cut to Excel's 31 characters), header row frozen, columns sized."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            sn = name[:31]
            df.to_excel(xw, sheet_name=sn, index=False)
            ws = xw.sheets[sn]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, start=1):
                width = max([len(str(col))] + [len(str(v)) for v in df[col].head(200)]) + 2
                ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = min(width, 60)
    return buf.getvalue()


def download_excel(sheets: dict[str, pd.DataFrame], name: str, label: str = "Download Excel", key: str | None = None) -> None:
    if not downloads_allowed():
        return
    st.download_button(label, excel_bytes(sheets), file_name=f"{name}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key=key or f"dlx_{name}", icon=":material/table_view:")


table = table_html
