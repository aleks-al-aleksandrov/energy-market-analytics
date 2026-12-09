# Pre-registration: pooled regional training (BG + RO + HU)

**Written:** 2026-12-09, before any result was computed. This file is committed before
`src/experiments/pooled_regional_experiment.py` runs, so the git history shows the rules came first.

## Why
- **The problem (live, 7 Nov – 9 Dec 2026, 28 days):** MAE €55.4 against €64.0 for "same hour yesterday", bias +€13
  (actual minus forecast). Three surge days (1, 3 and 7 Dec: too low by €106, €226 and €185 on average) are about a third of
  all live error. On calm or falling November days the forecast was €40–76 too high.
- **What the prices show:** Bulgaria clears at nearly the same price as Romania and Hungary (3 Dec: BG 478, RO 525,
  HU 560 €/MWh; 7 Dec: 455, 458, 457). The surges are regional coupling events, and ACER traces the 2024 SEE spikes to the
  region's evening flexibility shortage.
- **Hypothesis:** a model trained on Bulgarian rows only sees few surges. Romania and Hungary have the same kind of price
  formation, so training on their rows too (about three times the rows, and three times the surge examples) can teach the
  model how a regional price responds to its own load, renewables and recent prices, including at surge levels.
- **Why this is not a repeat:** earlier studies added *inputs* (neighbours' forecasts, German price, fuels, gas flows,
  outages, surge signals) or changed *weights or targets* on Bulgarian rows. None added *training rows* from other zones.
  The regional input group (`src/experiments/regional_experiment.py`) is held out of production because it hurt badly in the
  Aug–Oct 2026 surge; this study does not use it.

## Candidates (fixed now)

All candidates are the production LightGBM member: tuned parameters (`models/lgbm_best_params.json`), production features
(`feature_columns()`: the groups adopted on the CV months; the held "regional" group stays out), monthly refit, expanding
window.

| Variant | Training rows | Extra columns |
|---|---|---|
| `base` | Bulgarian rows only (this is `evaluate.walk_forward`) | none |
| `pool2` | Bulgarian + Romanian rows | `zone_RO`, `zone_HU` flags (0 on Bulgarian rows) |
| `pool3` | Bulgarian + Romanian + Hungarian rows | same flags |

**How a Romanian or Hungarian row is built (fixed now):** the same feature names, filled with that zone's own data:
- its own price history: the lags (24 h to 3 weeks), the D-1 mean / std / min / max, the 7-day mean and std;
- its own ENTSO-E day-ahead load, wind and solar forecasts, and the residual-load features derived from them;
- its own national holidays and bridge days; the clock features use the same (Sofia) hour for every zone, so a row is the
  same physical hour across the coupled market;
- the neighbour block keeps the absolute D-1 prices of RO, GR and HU, with each spread taken from the row's own price;
- inputs that exist only for Bulgaria (the weather points, Bulgarian cross-border flows, interconnector capacities) are left
  missing; LightGBM handles missing values natively.

Bulgarian rows are exactly the `base` rows; forecasts are scored on Bulgarian hours only. Every training row of every zone
has a delivery day before the test month, so nothing from the test month is used.

## Test
- **Scheme:** monthly refit, expanding window, the same skip rule as `evaluate.walk_forward` (at least 180 Bulgarian training
  days).
- **CV months:** 2024-07 to 2026-07, fixed by date.
- **Surge hours (for the guard):** the most expensive 5 % of CV hours by published price (`src/surge.py`, the scorecard's
  spike-hour metric).
- **Rule, per variant against `base`, all three needed:**
  1. overall CV MAE at least **€0.20/MWh lower**;
  2. Diebold-Mariano **p < 0.05** on all hours (absolute loss, averaged per day), after **Holm correction** over the two
     variants;
  3. CV surge-hour MAE **not higher** than `base`.
- **Several pass:** the lowest overall CV MAE wins. A pass is stage 1 only.
- **Stage 2, needed before any production change (a separate registration):** pooled training applied to the ensemble's
  tree members, run as a **shadow forecast** next to production with a decision date fixed in that registration. The live
  shadow record is the clean test.

## Reported only (never used to decide)
- Overall bias and skill against "same hour yesterday"; surge-hour MAE, bias and skill; DM statistics.
- Holdout Aug–Oct 2026 (looked at many times before, so not an untouched test).
- November 2026 and December 2026 to date (backtests on the latest local data, not the live record).
- The live surge days 1, 3 and 7 December 2026, as backtest days.

## Disclosed in advance
- The study uses the ENTSO-E Bulgarian wind and solar forecasts, as every earlier walk-forward study did; production
  replaces them with an estimate from the weather forecast (`src/res_proxy.py`) because they arrive after gate closure.
  The Romanian and Hungarian ENTSO-E forecasts are used only in training rows, which are historical by the time a model is
  trained.
- Before the run, the frame construction was checked (shapes, feature names, missing shares). No forecast was scored
  before this file was committed.
- Two variants are tested; the Holm correction covers both.

## What is not in this registration
- Regional ramp features, regional outages, BOA/CRPS weighting, an hour-conditional band, a foundation-model member: their
  own registrations (`docs/research/2026-12-improvement-research.md`).
- No new variants after the first results unless disclosed as added later.
