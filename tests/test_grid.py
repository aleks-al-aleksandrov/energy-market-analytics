"""Grid indicators: carbon intensity from the mix, shares, storage excluded, flows signed as imports."""
import numpy as np
import pandas as pd

from src import grid as G


def _h():
    idx = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    return pd.DataFrame({"gen_nuclear": [1000, 1000, np.nan], "gen_fossil_brown_coal_lignite": [1000, 0, np.nan],
                         "gen_solar": [0, 1000, np.nan], "gen_wind_onshore": [0, 0, np.nan], "gen_energy_storage": [500, 500, 500],
                         "flow_RO_to_BG": [300, 0, np.nan], "flow_BG_to_RO": [0, 200, np.nan], "price_BG": [100, 50, 80]}, index=idx)


def test_intensity_and_shares():
    i = G.indicators(_h())
    assert len(i) == 2                                              # the hour without generation data is dropped
    assert abs(i["carbon_g_kwh"].iloc[0] - (1000 * 12 + 1000 * 820) / 2000) < 1e-9     # storage not counted
    assert i["carbon_free_share"].iloc[1] == 1.0 and i["renewable_share"].iloc[1] == 0.5


def test_flows_are_imports_positive_and_missing_stays_missing():
    f = G.flows(_h())["RO"]
    assert f.iloc[0] == 300 and f.iloc[1] == -200 and np.isnan(f.iloc[2])
