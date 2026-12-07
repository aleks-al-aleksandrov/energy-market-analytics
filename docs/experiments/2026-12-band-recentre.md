# Pre-registration: a band that moves with the ensemble forecast

**Written:** 2026-12-07, before any result was computed. This file and its registry entry are committed before
`src/experiments/band_recentre_experiment.py` runs, so the git history shows the rules came first.

## Why
- **The problem:** live, the 10–90 % band holds the actual price 64 % of the time instead of 80 % (live alarm, issue #21).
- **What was seen on 7 Dec 2026 (disclosed):** in the forecast for 8 Dec the ensemble reached €475/MWh, while the raw 10 %
  and 90 % quantile models gave about €215–255 and €280–475. Those are plain LightGBM quantile models on the price level
  (`model_choice.json`: `level_adjusted_final_model` false), so they cannot go far above their training range. The ensemble
  can, through its level-adjusted and LEAR members. The band is located around a different level than the forecast it
  is meant to describe, and the adaptive layer (ACI) makes up for it by stretching one side (upper offset €206 that day).
- **What already failed:** a band from the members' spread (`band_experiment`), a re-test of the ACI step
  (`band_retest`), and scaled scores or an upper edge at the highest member (`2026-12-band-volatility-tail.md`). All kept the
  quantile band where it was; none moved it.

## Candidates (fixed now)
Every variant goes through the production adaptive conformal update unchanged (ACI, gamma 0.10, 180-day window,
`src/calibrate.py`), and its edges are widened to contain the ensemble forecast, as in production.

| Variant | Lower edge before ACI | Upper edge before ACI |
|---|---|---|
| `production` | q10 | q90 |
| `shift_lgbm` | q10 + (ensemble − LightGBM point) | q90 + (ensemble − LightGBM point) |
| `shift_q50` | q10 + (ensemble − q50) | q90 + (ensemble − q50) |

- **LightGBM point** is the monthly-refit LightGBM that the quantile models are trained with (`lightgbm` in
  `reports/predictions.csv`; live, the production LightGBM member in `reports/member_log.csv`).
- **q50** is the 50 % quantile model trained with q10 and q90 (`q50` in `reports/predictions.csv`). It is not logged live,
  so `shift_q50` has no live rows.
- Both shifts keep the band's width and only move it. No other change and no tuning after results.

## Test
- **Data:** `reports/phase1_predictions.csv` (ensemble `ada4`) joined with `reports/predictions.csv` (q10, q50, q90,
  `lightgbm`), as in the earlier band studies. CV months 2024-07 to 2026-07, fixed by date.
- **Rule (unchanged from `band_experiment`, `band_retest` and `band_tail_experiment`; CV months only):**
  1. CV coverage within **1 point of 80 %**;
  2. worst 30-day CV coverage at least **1 point above** production;
  3. CV width at most **5 % wider** than production.
  Several pass: the best worst-30-day coverage wins.
- **If one passes:** production centres the raw quantile band on the ensemble the same way before the ACI update (the daily
  update logs the shifted raw band so ACI keeps scoring what it publishes). Two candidates, so a false pass is possible.

## Reported only (never used to decide)
- Coverage on the most expensive 5 % of hours, the share above the band.
- Holdout Aug - Oct 2026 (inspected before, not untouched) and the live days (`shift_lgbm` only).
- The live record stays the clean test: an adopted band is judged there after about 30 live days.

## Result (added after the run, 7 December 2026)
`reports/band_recentre.csv`, `reports/band_recentre_choice.json`; CV Jul 2024 - Jul 2026, 701 days on common hours:

| Variant | CV coverage | Worst 30-day CV | CV width (€) | Most expensive 5 %: covered | Passes |
|---|---|---|---|---|---|
| `production` | 80.0 % | 73.1 % | 67.8 | 55.5 % | — |
| `shift_lgbm` | 79.9 % | 73.8 % (+0.7) | 67.8 | 52.3 % | no (worst-window gain under 1 point) |
| `shift_q50` | 80.0 % | 74.3 % (+1.2) | 69.8 (+2.9 %) | 59.0 % | **yes** |

**`shift_q50` passes all three parts and is adopted.** The margin is small (1.2 points against a 1-point bar), so this is
a modest change, not a cure for the live coverage gap. Reported only: holdout Aug - Oct 2026 coverage 81.3 % → 81.7 %,
the most expensive 5 % covered 73.9 % → 80.2 %. **Live: no live day could be scored.** The local copy of the market prices
ends on 29 Nov and the only live member rows are for 8 Dec, which has no prices yet. Disclosed limitation: the study
used the ensemble's CV predictions with ENTSO-E wind/solar (`ada4`); production now estimates wind/solar from the weather
forecast (`wx_ws`), whose CV error is almost the same (€21.41 vs €21.34).
