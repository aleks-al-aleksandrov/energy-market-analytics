"""The Bulgarian grid hour by hour: generation mix, carbon intensity, renewable and carbon-free shares, and flows per neighbour.

Carbon intensity here is *production-based*: grams of CO2-equivalent per kWh generated inside Bulgaria, from life-cycle emission
factors per technology. Imports are not traced back to the plants that produced them, and storage is left out of the mix (its
energy was already counted when it was generated). Factors: IPCC AR5 (2014), Annex III, life-cycle medians; waste has no IPCC
median and uses an estimate. Bulgarian lignite plants are older than the IPCC median coal plant, so the coal figure is, if
anything, on the low side.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# column -> (label, gCO2eq/kWh, renewable, carbon-free)
SOURCES: dict[str, tuple[str, float, bool, bool]] = {
    "gen_nuclear": ("Nuclear", 12, False, True),
    "gen_fossil_brown_coal_lignite": ("Lignite", 820, False, False),
    "gen_fossil_hard_coal": ("Hard coal", 820, False, False),
    "gen_fossil_gas": ("Gas", 490, False, False),
    "gen_hydro_run_of_river_and_pondage": ("Hydro (run-of-river)", 24, True, True),
    "gen_hydro_water_reservoir": ("Hydro (reservoir)", 24, True, True),
    "gen_wind_onshore": ("Wind", 11, True, True),
    "gen_solar": ("Solar", 48, True, True),
    "gen_biomass": ("Biomass", 230, True, False),
    "gen_waste": ("Waste", 330, False, False),
}
STORAGE = ["gen_hydro_pumped_storage", "gen_energy_storage"]
NEIGHBOURS = ["RO", "GR", "RS", "MK", "TR"]
FACTOR_SOURCE = "IPCC AR5 (2014) Annex III life-cycle medians; waste is an estimate"


def mix(h: pd.DataFrame) -> pd.DataFrame:
    """Generation per source in MW (storage excluded), only hours where most sources are reported."""
    cols = [c for c in SOURCES if c in h]
    g = h[cols]
    ok = g.notna().sum(axis=1) >= max(3, int(0.6 * len(cols)))
    return g[ok].fillna(0.0).clip(lower=0.0)


def indicators(h: pd.DataFrame) -> pd.DataFrame:
    """Per hour: total generation (MW), carbon intensity (g/kWh), renewable and carbon-free shares (0-1)."""
    g = mix(h)
    total = g.sum(axis=1).replace(0, np.nan)
    ef = pd.Series({c: SOURCES[c][1] for c in g.columns})
    ren = [c for c in g.columns if SOURCES[c][2]]
    cfree = [c for c in g.columns if SOURCES[c][3]]
    return pd.DataFrame({"generation_mw": total, "carbon_g_kwh": (g * ef).sum(axis=1) / total,
                         "renewable_share": g[ren].sum(axis=1) / total, "carbon_free_share": g[cfree].sum(axis=1) / total})


def flows(h: pd.DataFrame) -> pd.DataFrame:
    """Net physical flow per neighbour in MW: positive = import into Bulgaria."""
    out = {}
    for z in NEIGHBOURS:
        a, b = f"flow_{z}_to_BG", f"flow_BG_to_{z}"
        if a in h and b in h:
            net = h[a].fillna(0) - h[b].fillna(0)
            out[z] = net.where(h[a].notna() | h[b].notna())          # both missing = unknown, not zero
    return pd.DataFrame(out, index=h.index)


def by_hour_of_day(h: pd.DataFrame, days: int = 365) -> pd.DataFrame:
    """Average price and carbon intensity by local hour of day over the last `days` with generation data."""
    ind = indicators(h)
    ind = ind[ind.index >= ind.index.max() - pd.Timedelta(days=days)]
    d = ind.join(h["price_BG"], how="inner")
    return d.groupby(d.index.hour)[["price_BG", "carbon_g_kwh", "renewable_share"]].mean()
