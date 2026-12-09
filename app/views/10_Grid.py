"""Grid & carbon: pick any hour and see the regional prices, Bulgaria's generation mix, its carbon intensity and the flows to each neighbour."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import theme as T
from i18n import tr

from src import grid as G

T.setup("Grid & carbon")
top = st.container()
m = T.load_market()
if m is None:
    with top:
        T.header("Grid", "Grid & carbon", "Generation mix, carbon intensity and cross-border flows, hour by hour.")
    T.missing("Market data")
    st.stop()


@st.cache_data(show_spinner=False)
def _prep(version: float | None):
    ind = G.indicators(m)
    fl = G.flows(m)
    gm = G.mix(m)
    return ind, fl, gm


ind, fl, gm = _prep(T._mtime("market_hourly.parquet"))
if ind.empty:
    with top:
        T.header("Grid", "Grid & carbon", "Generation mix, carbon intensity and cross-border flows, hour by hour.")
    T.missing("Generation data")
    st.stop()

last = ind.index.max()
days = pd.date_range(last.normalize() - pd.Timedelta(days=13), last.normalize(), freq="D")
with T.controls("Pick a moment"):
    c1, c2 = st.columns([2, 1])
    day = c1.select_slider("Day", options=list(days), value=days[-1], format_func=lambda d: f"{d:%a %d %b}")
    max_h = last.hour if day == days[-1] else 23
    hour = c2.select_slider("Hour (Sofia time)", options=list(range(max_h + 1)), value=min(20, max_h), format_func=T.hour_label)
# J18: the newest day here is the newest day with generation data, which ENTSO-E publishes a few days late; say so
st.caption(T.tr(f"Generation data runs to {last:%a %d %b, %H:%M} Sofia time: ENTSO-E publishes actual generation a few days after "
                "the day, so the newest day here is older than the newest price."))
t = min(pd.Timestamp(day) + pd.Timedelta(hours=hour), last)
if t not in ind.index:                       # a gap in the generation data: use the nearest reported hour
    t = ind.index[ind.index.get_indexer([t], method="nearest")[0]]
row, frow = ind.loc[t], fl.loc[t] if t in fl.index else pd.Series(dtype=float)
price = m.loc[t, "price_BG"] if t in m.index else np.nan

yr = ind[ind.index >= last - pd.Timedelta(days=365)]
with top:
    T.header("Grid", "Grid & carbon",
             "Pick any hour of the last two weeks: the regional prices, what Bulgaria was burning or harvesting, how clean it was, "
             "and where the power flowed. Carbon intensity is computed from the generation mix with published life-cycle factors.",
             ["Hourly", "Production-based carbon", "Flows per neighbour", "ENTSO-E data"],
             headline=(f"On {t:%a %d %b}, {T.hour_label(t.hour)}, power cost <b>€{price:.0f}/MWh</b> and each kWh made in Bulgaria emitted about "
                       f"<b>{row.carbon_g_kwh:.0f} g CO₂</b>; <b>{100 * row.carbon_free_share:.0f}%</b> came from carbon-free sources. "
                       f"Over the last year the average was {yr.carbon_g_kwh.mean():.0f} g."))

T.toc([("moment", "The moment"), ("week", "Two weeks"), ("clean", "Clean vs cheap"), ("method", "How it is computed")])

# --- the moment ----------------------------------------------------------------------------------------------------------------
T.section("The moment", anchor="moment", subtitle=f"{t:%A %d %B %Y}, {T.hour_label(t.hour)} Sofia time")
k = st.columns(5)
T.kpi(k[0], "Price", T.fmt_eur(price, 0) if pd.notna(price) else "—", "EUR/MWh, day-ahead", accent=True)
T.kpi(k[1], "Carbon intensity", f"{row.carbon_g_kwh:.0f}", "g CO₂eq per kWh generated",
      delta=T.delta_chip(100 * (row.carbon_g_kwh / yr.carbon_g_kwh.mean() - 1), "% vs 1-year avg", good_when_up=False, digits=0))
T.kpi(k[2], "Carbon-free", f"{100 * row.carbon_free_share:.0f}%", "nuclear, hydro, wind, solar")
T.kpi(k[3], "Renewable", f"{100 * row.renewable_share:.0f}%", "hydro, wind, solar, biomass")
ni = frow.sum() if len(frow) and frow.notna().any() else np.nan
T.kpi(k[4], "Net position", f"{ni:+,.0f} MW".replace("-", "−") if pd.notna(ni) else "—", "net import" if pd.notna(ni) and ni > 0 else "net export")

ISO = {"BG": "BGR", "RO": "ROU", "GR": "GRC", "HU": "HUN", "RS": "SRB", "MK": "MKD", "TR": "TUR"}
CENTRE = {"BG": (42.7, 25.3), "RO": (45.9, 24.9), "GR": (39.5, 22.0), "HU": (47.2, 19.4), "RS": (44.0, 20.9), "MK": (41.6, 21.7), "TR": (40.9, 28.9)}
c1, c2 = st.columns([1.15, 1])
with c1, T.card("Prices and flows at this hour", "Shade = day-ahead price · arrows = net physical flow, width ∝ MW (no price data for RS, MK, TR)",
                help="Arrow direction shows where power went. Bulgaria, Romania, Greece and Hungary are coupled in SDAC; Serbia, North Macedonia "
                     "and Turkey are not, so their prices are not in the data."):
    zones = [z for z in ("BG", "RO", "GR", "HU") if f"price_{z}" in m and pd.notna(m.loc[t, f"price_{z}"])]
    pz = {z: float(m.loc[t, f"price_{z}"]) for z in zones}
    _py = m["price_BG"][m.index >= last - pd.Timedelta(days=365)]
    _p5, _p95 = _py.quantile(0.05), _py.quantile(0.95)
    fig = go.Figure(go.Choropleth(locations=[ISO[z] for z in zones], z=[pz[z] for z in zones], text=zones,
                                  colorscale=[[0, "#3a2c10"], [0.5, "#a06c0f"], [1, "#f0b232"]], marker=dict(line=dict(color=T.BG, width=1.2)),
                                  zmin=float(_p5), zmax=float(_p95),         # fixed over the year, so a colour means the same price at every hour
                                  colorbar=dict(title=dict(text="€/MWh", side="right"), len=0.6),
                                  hovertemplate="%{text}<br><b>€%{z:.1f}/MWh</b><extra></extra>"))
    mx = max([abs(v) for v in frow.dropna()] + [1.0])
    for z, v in frow.dropna().items():
        if abs(v) < 1:
            continue
        a, b = (CENTRE[z], CENTRE["BG"]) if v > 0 else (CENTRE["BG"], CENTRE[z])
        col = T.BLUE if v > 0 else T.ACCENT
        fig.add_trace(go.Scattergeo(lat=[a[0], b[0]], lon=[a[1], b[1]], mode="lines", line=dict(width=1.5 + 7 * abs(v) / mx, color=col),
                                    hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scattergeo(lat=[b[0] * 0.75 + a[0] * 0.25], lon=[b[1] * 0.75 + a[1] * 0.25], mode="markers",
                                    marker=dict(symbol="triangle-up", size=11, color=col, angle=float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))),
                                    hovertemplate=f"{z}: {'import' if v > 0 else 'export'} <b>{abs(v):,.0f} MW</b><extra></extra>", showlegend=False))
    labels = [f"<b>{z}</b>" + (f"<br>€{pz[z]:.0f}" if z in pz else "") + (f"<br>{'→ BG' if frow[z] > 0 else 'BG →'} {abs(frow[z]):,.0f} MW" if z in frow and pd.notna(frow[z]) and abs(frow[z]) >= 1 else "")
              for z in CENTRE]
    fig.add_trace(go.Scattergeo(lat=[CENTRE[z][0] for z in CENTRE], lon=[CENTRE[z][1] for z in CENTRE], text=labels, mode="text",
                                textfont=dict(color=T.TEXT, size=11, family=T.FONT), hoverinfo="skip", showlegend=False))
    fig.update_geos(projection_type="mercator", lataxis_range=[36.5, 48.5], lonaxis_range=[17, 31.5], showframe=False, bgcolor="rgba(0,0,0,0)",
                    showland=True, landcolor=T.SURFACE_2, showcountries=True, countrycolor=T.BORDER, showcoastlines=True, coastlinecolor=T.BORDER,
                    showocean=True, oceancolor=T.BG, showlakes=False)
    fig.update_layout(margin=dict(l=0, r=0, t=6, b=0), hovermode="closest")
    T.chart(fig, 420, legend=False, table=False, desc="Map of Bulgaria and its neighbours shaded by price, with arrows for the net flow on each border.")
    st.markdown(T.legend_html([("Import into Bulgaria", T.BLUE), ("Export from Bulgaria", T.ACCENT)]), unsafe_allow_html=True)
with c2, T.card("What Bulgaria generated", "MW per source at this hour · storage not counted", help="ENTSO-E actual generation per production type."):
    g = gm.loc[t] if t in gm.index else pd.Series(dtype=float)
    g = g[g > 0].sort_values()
    names = [tr(G.SOURCES[c][0]) for c in g.index]
    colors = [T.gen_color(c.removeprefix("gen_")) for c in g.index]
    fig = go.Figure(go.Bar(x=g.values, y=names, orientation="h", marker=dict(color=colors, cornerradius=4),
                           text=[f"{v:,.0f}" for v in g.values], textposition="outside", cliponaxis=False,
                           customdata=[G.SOURCES[c][1] for c in g.index],
                           hovertemplate="%{y}: <b>%{x:,.0f} MW</b> · %{customdata} g/kWh<extra></extra>"))
    fig.update_xaxes(title="MW", range=[0, (g.max() if len(g) else 1) * 1.25])
    T.chart(fig, 420, legend=False)

# --- two weeks ---------------------------------------------------------------------------------------------------------------------
T.section("Two weeks", anchor="week", subtitle="The mix, the carbon intensity and the price around the chosen hour · the vertical line marks it")
w0 = days[0]
gw = gm[gm.index >= w0]
grp = {}
for c in gw.columns:
    grp.setdefault(T.gen_group(c.removeprefix("gen_")), []).append(c)
order = [x for x in T.GEN_ORDER if x in grp]
with T.card("Generation mix", "MW stacked by source group", T.legend_html([(x, T.P.GEN_GROUP_COLOR[x]) for x in order], "box")):
    fig = go.Figure()
    for x in order:
        fig.add_trace(go.Scatter(x=gw.index, y=gw[grp[x]].sum(axis=1), name=x, stackgroup="mix", mode="lines",
                                 line=dict(width=0.6, color=T.P.GEN_GROUP_COLOR[x]), fillcolor=T.rgba(T.P.GEN_GROUP_COLOR[x], .8),
                                 hovertemplate=x + ": <b>%{y:,.0f} MW</b><extra></extra>"))
    fig.add_vline(x=t, line=dict(color=T.TEXT, width=1.5))
    fig.update_yaxes(title="MW")
    T.chart(fig, 300, legend=False)
iw = ind[ind.index >= w0].join(m["price_BG"], how="left")
c1, c2 = st.columns(2)
with c1, T.card("Carbon intensity", "g CO₂eq per kWh generated in Bulgaria"):
    fig = go.Figure(go.Scatter(x=iw.index, y=iw["carbon_g_kwh"], mode="lines", line=dict(color=T.AQUA, width=2),
                               hovertemplate="<b>%{y:.0f} g/kWh</b><extra></extra>"))
    fig.add_vline(x=t, line=dict(color=T.TEXT, width=1.5))
    fig.update_yaxes(title="g/kWh")
    T.chart(fig, 260, legend=False)
with c2, T.card("Day-ahead price", "EUR/MWh"):
    fig = go.Figure(go.Scatter(x=iw.index, y=iw["price_BG"], mode="lines", line=dict(color=T.ACCENT, width=2),
                               hovertemplate="<b>€%{y:.0f}</b><extra></extra>"))
    fig.add_vline(x=t, line=dict(color=T.TEXT, width=1.5))
    fig.update_yaxes(title="EUR/MWh")
    T.chart(fig, 260, legend=False)

# --- clean vs cheap ----------------------------------------------------------------------------------------------------------------
T.section("Clean vs cheap", anchor="clean", subtitle="Are the cleanest hours also the cheapest? Last 12 months, by hour of the day")
bh = G.by_hour_of_day(m)
d = ind.join(m["price_BG"], how="inner")
d = d[d.index >= last - pd.Timedelta(days=365)]
rho = d["price_BG"].corr(d["carbon_g_kwh"], method="spearman")
c1, c2 = st.columns(2)
with c1, T.card("Average carbon intensity by hour", "g CO₂eq per kWh · local time"):
    fig = go.Figure(go.Bar(x=bh.index, y=bh["carbon_g_kwh"], marker=dict(color=T.AQUA, cornerradius=3),
                           hovertemplate="%{x}:00 · <b>%{y:.0f} g/kWh</b><extra></extra>"))
    T.hour_axis(fig, "x")
    fig.update_yaxes(title="g/kWh")
    T.chart(fig, 280, legend=False)
with c2, T.card("Average price by hour", "EUR/MWh · local time"):
    fig = go.Figure(go.Bar(x=bh.index, y=bh["price_BG"], marker=dict(color=T.ACCENT, cornerradius=3),
                           hovertemplate="%{x}:00 · <b>€%{y:.0f}</b><extra></extra>"))
    T.hour_axis(fig, "x")
    fig.update_yaxes(title="EUR/MWh")
    T.chart(fig, 280, legend=False)
clean_h, cheap_h = int(bh["carbon_g_kwh"].idxmin()), int(bh["price_BG"].idxmin())
dirty_h, dear_h = int(bh["carbon_g_kwh"].idxmax()), int(bh["price_BG"].idxmax())
T.takeaway(f"The cleanest hour on average is <b>{clean_h}:00</b> and the cheapest is <b>{cheap_h}:00</b>; the dirtiest is {dirty_h}:00 and the dearest "
           f"{dear_h}:00. Hour by hour, price and carbon intensity move together (Spearman ρ = <b>{rho:.2f}</b>): when solar and wind are plentiful, "
           "lignite plants turn down and prices fall, so shifting use to the midday solar hours usually saves both money and CO₂.", "insight")

# --- method ------------------------------------------------------------------------------------------------------------------------
T.section("How it is computed", anchor="method")
fac = pd.DataFrame({"g CO₂eq/kWh": [v[1] for v in G.SOURCES.values()],
                    "Renewable": [tr("yes") if v[2] else "—" for v in G.SOURCES.values()],
                    "Carbon-free": [tr("yes") if v[3] else "—" for v in G.SOURCES.values()]},
                   index=[tr(v[0]) for v in G.SOURCES.values()])
fac.index.name = tr("Source")
c1, c2 = st.columns([1, 1.2])
with c1:
    T.table(fac, fmt={"g CO₂eq/kWh": "{:.0f}"})
with c2:
    st.markdown("<div class='info-card'><ul>"
                f"<li>{tr('<b>Production-based</b>: grams per kWh generated inside Bulgaria. Imports are not traced back to the plants that made them, so this is not the carbon content of what Bulgarian consumers use.')}</li>"
                f"<li>{tr('<b>Life-cycle factors</b>: IPCC AR5 (2014) Annex III medians, including construction and fuel supply. Waste has no IPCC median and uses an estimate.')}</li>"
                f"<li>{tr('<b>Storage</b> (pumped hydro, batteries) is left out: its energy was already counted when it was generated.')}</li>"
                f"<li>{tr('<b>Lignite</b> uses the IPCC coal median; Bulgaria’s older lignite plants are likely dirtier, so the true figure is, if anything, higher.')}</li>"
                f"<li>{tr('Source: ENTSO-E actual generation per production type and physical flows. Data through')} {last:%d %b %Y %H:%M}.</li>"
                "</ul></div>", unsafe_allow_html=True)

T.next_steps([("views/1_Price_Drivers.py", "Price drivers", "Residual load, the duck curve and which plants set the price."),
              ("views/2_Cross_Border.py", "Cross-border", "How often Bulgaria shares a price with its neighbours."),
              ("views/9_How_to_Read.py", "How to read this", "Every number on the dashboard in plain language.")])
