"""Plotly templates and the chart wrapper: every chart gets a table twin, a description and labels.

Part of the design system in theme.py, which re-exports every name here: pages call T.<name>. Import
theme, not this module, so the palette and the session state are set up first."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import theme as T
import theme_tables as _tables
from i18n import tr


def _build_template(m: str) -> go.layout.Template:
    p = T.PALETTES[m]
    axis = dict(gridcolor=p["GRID"], gridwidth=1, zeroline=False, showline=False, ticks="", tickfont=dict(size=12, color=p["MUTED"]),
                title=dict(font=dict(size=12, color=p["TEXT_2"]), standoff=8), automargin=True)
    return go.layout.Template(layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=T.FONT, color=p["TEXT_2"], size=12),
        xaxis={**axis, "showgrid": False, "showspikes": True, "spikemode": "across", "spikethickness": 1,
               "spikecolor": p["MUTED_DIM"], "spikedash": "solid", "spikesnap": "cursor"},
        yaxis={**axis, "showgrid": True},
        colorway=[p["YELLOW"], p["BLUE"], p["MAGENTA"], p["GREEN"], p["VIOLET"], p["AQUA"]],
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.0, x=0, xanchor="left",
                    font=dict(size=12, color=p["TEXT_2"]), itemsizing="constant", title=None),
        margin=dict(l=4, r=8, t=24, b=4),
        hoverlabel=dict(bgcolor=p["SURFACE_2"], bordercolor=p["BORDER"], font=dict(family=T.FONT, size=13, color=p["TEXT"])),
        hovermode="x unified", hoverdistance=40, bargap=0.2, bargroupgap=0.08,
        coloraxis=dict(colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(size=12, color=p["MUTED"]))),
    ))



for _m in T.MODES:
    pio.templates[f"ema_{_m}"] = _build_template(_m)
pio.templates.default = "plotly_dark+ema_dark"
del _m


PLOT_CONFIG = {"displayModeBar": False, "displaylogo": False, "scrollZoom": False, "responsive": True}


def template() -> str:
    m = T.mode()
    return f"{'plotly_dark' if m == 'dark' else 'plotly_white'}+ema_{m}"


def range_buttons(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(rangeselector=dict(
        buttons=[dict(count=1, label="1M", step="month", stepmode="backward"), dict(count=3, label="3M", step="month", stepmode="backward"),
                 dict(count=1, label="1Y", step="year", stepmode="backward"), dict(step="all", label="All")],
        bgcolor=T.P.SURFACE_2, activecolor=T.rgba(T.P.ACCENT, 0.5), bordercolor=T.P.BORDER, borderwidth=1,
        font=dict(size=12, color=T.P.TEXT_2), x=1, xanchor="right", y=1.02, yanchor="bottom"))
    return fig


def direct_label(fig: go.Figure, x, y, text: str, color: str, yshift: int = 0, xshift: int = 8) -> None:
    """End-of-line label: coloured dot (identity) + text in an ink token (text never wears the data colour)."""
    fig.add_annotation(x=x, y=y, text=f"<span style='color:{color}'>●</span> {html.escape(text)}", showarrow=False,
                       xanchor="left", xshift=xshift, yshift=yshift, font=dict(size=12, color=T.P.TEXT_2))


def annotate(fig: go.Figure, x, y, text: str, ay: int = -34, ax: int = 0) -> None:
    """A single labelled event/extreme with a thin leader line (use sparingly: the story, not every point)."""
    fig.add_annotation(x=x, y=y, text=html.escape(text), showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=T.P.MUTED_DIM,
                       ax=ax, ay=ay, font=dict(size=12, color=T.P.TEXT), bgcolor=T.P.SURFACE_2, bordercolor=T.P.BORDER, borderpad=4)


def fig_to_df(fig: go.Figure, max_cells: int = 6000) -> pd.DataFrame | None:
    """Best-effort tabular equivalent of a figure (the WCAG-clean twin of the chart). None if it has no sensible table."""
    series, hm = [], None
    for t in fig.data:
        typ = t.type
        name = (getattr(t, "name", None) or "").strip()
        if typ in ("scatter", "scattergl", "bar", "waterfall") and getattr(t, "x", None) is not None and getattr(t, "y", None) is not None:
            if not name or getattr(t, "hoverinfo", None) == "skip" or getattr(t, "showlegend", True) is False:
                continue
            horizontal = getattr(t, "orientation", None) == "h"
            cat, val = (t.y, t.x) if horizontal else (t.x, t.y)
            if cat is None or val is None or len(cat) != len(val):
                continue
            s = pd.Series(list(val), index=list(cat), name=name)
            series.append(s[~s.index.duplicated(keep="first")])
        elif typ == "heatmap" and hm is None and t.z is not None:
            z = np.asarray(t.z, dtype=float)
            if z.size <= max_cells:
                hm = pd.DataFrame(z, index=[str(v) for v in t.y], columns=[str(v)[:10] for v in t.x])
        elif typ == "barpolar" and getattr(t, "theta", None) is not None and getattr(t, "r", None) is not None:
            s_ = pd.Series(list(t.r), index=[str(v) for v in t.theta], name=name or "value")
            series.append(s_[~s_.index.duplicated(keep="first")])
        elif typ == "pie" and t.labels is not None:
            series.append(pd.Series(list(t.values), index=list(t.labels), name=name or "value"))
    if hm is not None:
        return hm
    if not series:
        return None
    df = pd.concat(series, axis=1, sort=False)
    if df.size > max_cells:
        return None
    if isinstance(df.index, pd.DatetimeIndex) or (len(df) and isinstance(df.index[0], (pd.Timestamp, np.datetime64))):
        idx = pd.to_datetime(df.index)
        df.index = idx.strftime("%Y-%m-%d %H:%M" if (idx.hour != 0).any() else "%Y-%m-%d")
    return df


def _category(v: str) -> str:
    """A chart category in the viewer's language. Model feature names (price_lag48) and dates stay as they are."""
    if "_" in v or not any(c.isalpha() for c in v):
        return v
    return tr(v)


def _localize_fig(fig: go.Figure) -> None:
    """Translate the words a viewer reads in a figure (axis titles, series names, annotations, hover text)."""
    from i18n import lang
    if lang() == "en":
        return
    for ax in (fig.layout.xaxis, fig.layout.yaxis):
        if ax.title and ax.title.text:
            ax.title.text = tr(ax.title.text)
    for k in list(fig.layout):
        if k.startswith(("xaxis", "yaxis")) and fig.layout[k].title and fig.layout[k].title.text:
            fig.layout[k].title.text = tr(fig.layout[k].title.text)
    for t in fig.data:
        if getattr(t, "name", None):
            t.name = tr(t.name)
        if getattr(t, "hovertemplate", None):
            t.hovertemplate = tr(t.hovertemplate)
        for axis in ("x", "y"):            # category labels (bar and box charts): words are translated, feature names stay
            vals = getattr(t, axis, None)
            if vals is not None and len(vals) and all(isinstance(v, str) for v in vals):
                setattr(t, axis, [_category(v) for v in vals])
        if t.type == "heatmap" and getattr(t, "colorbar", None) and t.colorbar.title and t.colorbar.title.text:
            t.colorbar.title.text = tr(t.colorbar.title.text)
    for a in fig.layout.annotations:
        if a.text and "<span" not in a.text:
            a.text = tr(a.text)
    for um in fig.layout.updatemenus:
        for b in um.buttons:
            b.label = tr(b.label)


def chart(fig: go.Figure, height: int = 360, legend: bool = True, key: str | None = None, table: bool = True,
          desc: str = "") -> None:
    """Render a themed Plotly chart + a screen-reader description + a collapsed table view with CSV download."""
    _localize_fig(fig)
    fig.update_layout(height=height, showlegend=legend, template=template(), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=T.FONT, color=T.P.TEXT_2, size=12))
    T._CURRENT["n"] += 1
    title, sub = T._CURRENT["title"], T._CURRENT["subtitle"]
    label = " ".join(tr(x) for x in (title, sub, desc) if x)
    if label:
        st.markdown(f"<div class='sr-only' role='note'>{tr('Chart')}: {html.escape(label)}</div>", unsafe_allow_html=True)
    st.plotly_chart(fig, config=PLOT_CONFIG, width="stretch", theme=None, key=key or f"chart_{T._CURRENT['n']}")
    if table:
        df = fig_to_df(fig)
        if df is not None and len(df):
            with st.expander("Table view", icon=":material/table:"):   # translated by the i18n hook
                shown = df.head(120)
                num = {c: "{:,.2f}" for c in shown.columns if pd.api.types.is_numeric_dtype(shown[c])}
                shown = shown.copy()
                shown.columns = [str(c) for c in shown.columns]
                _tables.table_html(shown, num)
                if len(df) > 120:
                    st.caption(tr(f"Showing the first 120 of {len(df):,} rows. Download for the full data."))
                if _tables.downloads_allowed():
                    st.download_button("Download CSV", df.to_csv().encode("utf-8"), file_name=f"{_slug(title or 'chart')}.csv",
                                       mime="text/csv", key=f"dl_{T._CURRENT['n']}", icon=":material/download:")


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in s.lower()).strip("-")[:48] or "chart"
