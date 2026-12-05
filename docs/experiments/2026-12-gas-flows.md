# Pre-registration: ENTSOG gas flows as forecast inputs (ADR-0002, item 4)

**Written:** 2026-12-04, before any result was computed. Committed before `src/experiments/gas_experiment.py` runs.

## Why
- **Hypothesis:** gas-fired plants set the Bulgarian price in tight hours. A cold snap or heavy gas burn shows up first in
  national gas demand and in withdrawals from Chiren storage, and the model sees neither today (it has TTF prices and
  weather, not the gas system's own state).
- **Data:** ENTSOG transparency platform, Bulgartransgaz daily physical flows (`src/entsog.py`), gas days Dec 2022 to now,
  full coverage.

## Timing and what the backtest can and cannot show
- Gas day G is first published around 10:00-12:30 CET on G+1 and revised for several days afterwards. The API returns the
  latest revision only.
- **Lag fixed at gas day D-3 for delivery day D:** published on D-2, a full day before gate closure (12:00 CET on D-1). The
  backtest still uses revised values; their size is measured from the vintage log (`reports/entsog_vintage.csv`, from
  4 Dec 2026 on) and reported with the result.
- The live record, once a passing variant is in production, is the clean test.

## Candidate (fixed now, one variant)

| Variant | Adds to the production LightGBM features |
|---|---|
| `base` | nothing |
| `gas` | `gas_demand` (Bulgarian consumption, gas day D-3), `gas_demand_anom` (that minus the mean of the 7 gas days ending on D-3), `gas_storage_net` (Chiren withdrawal minus injection, D-3) |

Transit flows (TurkStream, Serbia, Greece) are ingested and logged but not tested: they describe through-flow to other
countries, not Bulgaria's own balance.

## Test
- **Model and scheme:** production LightGBM member, tuned parameters, monthly refit, expanding window (`evaluate.walk_forward`).
- **CV months:** 2024-07 to 2026-07.
- **Rule, `gas` against `base`; it passes by either route:**
  1. the usual point-forecast rule: CV MAE at least €0.10/MWh lower **and** Diebold-Mariano p < 0.05; or
  2. the surge rule of ADR-0002: CV surge-hour MAE (top 5 % of CV hours) at least €2.0/MWh lower, DM p < 0.05 on those
     hours, **and** overall CV MAE at most €0.10/MWh worse.
  Two routes give two chances of a false pass at 5 % each; a pass is stage 1 only.
- **Stage 2 (separate run):** the features go into every member of the adaptive ensemble, which must pass the same rule
  against the production ensemble on the same CV months.

## Reported only
- Holdout Aug-Oct 2026, the October surge, November 2026 (not untouched).
- Size of revisions between first publication and the value used, from the vintage log, once it has a few weeks.
