# Pre-registration: recalibrating the top of the forecast (surge study 4)

**Written:** 2026-12-06, before any result was computed. This file and its registry entry are committed before
`src/experiments/surge_recal_experiment.py` runs, so the git history shows the rules came first.

## Why
- **The problem:** on the most expensive 5 % of hours the production ensemble is far too low (CV Jul 2024 - Jul 2026:
  surge-hour MAE €91.7/MWh, bias about −€77). Live it does worse than "same hour yesterday" on those hours.
- **What already failed:** new inputs (`2026-12-surge-signals.md`, `2026-12-gas-flows.md`), daily-level corrections
  (`src/experiments/level_experiment.py`), band variants (`2026-12-band-volatility-tail.md`) and surge-focused training
  (`2026-12-surge-training.md`).
- **Part already fixed elsewhere (disclosed, not part of this test):** live runs before about 08:50 UTC had no load forecast
  for the delivery day. In the wind/solar study (`2026-12-live-res-forecast.md`, CV, reported scenario) the surge-hour
  MAE of the adopted model is €89.9 with the load forecast and €130.3 without it. Since PR #44, early runs wait for it.

## Diagnostic seen before writing this (disclosed)
Before this registration I looked at one table on the **CV months** of `reports/phase1_predictions.csv` (column `ada4`,
the production ensemble): the mean actual price per band of the forecast.

| Forecast band (quantile of CV forecasts) | Hours | Mean forecast | Mean actual | Actual − forecast |
|---|---|---|---|---|
| below 50 % | 9,132 | 70.0 | 69.0 | −1.0 |
| 50 – 80 % | 5,479 | 126.0 | 126.7 | +0.7 |
| 80 – 90 % | 1,826 | 161.8 | 161.2 | −0.6 |
| 90 – 95 % | 913 | 190.8 | 188.7 | −2.1 |
| 95 – 98 % | 548 | 227.1 | 236.0 | +8.8 |
| 98 – 99 % | 183 | 277.3 | 289.5 | +12.2 |
| top 1 % | 183 | 386.9 | 419.0 | +32.1 |

- **What it suggests:** when the forecast is already high, the actual price is higher still. The forecast compresses its own top.
- **What it also shows:** on hours where the forecast is in its top 5 %, the bias is only about −€14. Most of the −€77 on
  surge hours (selected by the **actual** price) comes from surges the forecast did not see at all. Recalibration cannot fix
  those, so the expected gain is small, and the €2 surge rule may well not be met. That is reported either way.
- Because the idea came from looking at CV data, a pass is weaker evidence than a pass in a study planned blind. The
  recalibration is fitted on earlier months only (below), so every scored month is still out of sample.

## Candidates (fixed now)

Both are a monotone layer on the production ensemble's output `f` (`ada4`). No model is retrained.

| Variant | What it does |
|---|---|
| `base` | `ada4` as it is |
| `iso` | `f + g(f)`, where `f + g(f)` is an isotonic (increasing) fit of the actual price on `f`. Above the largest fitted forecast, `g` stays at its value at that point (the fit is not allowed to cap the forecast); below the smallest, the same at the bottom |
| `tail` | `f + b × max(f − k, 0)`, where `k` is the 90th percentile of the fitted forecasts and `b` is the least-squares slope through the origin of `actual − f` on `f − k` over the fitted hours with `f > k`; `b` is clipped to [0, 1] |

- **Fitting (walk-forward):** for each scored month `m`, the layer is fitted on every earlier hour in the file (months
  before `m`, CV and later) and applied to month `m`. With fewer than 6 earlier months, the layer is the identity
  (Jul – Dec 2024 equal `base`).
- No tuning after results: the 6-month warm-up, the 90th-percentile knot and the [0, 1] clip are fixed here.

## Test
- **CV months:** 2024-07 to 2026-07, fixed by date (as every earlier study).
- **Surge hours:** the most expensive 5 % of CV hours by published price (`src.surge.surge_metrics`, the scorecard's metric).
- **Rule (ADR-0002 surge rule, `src.surge`), per variant against `base`, all three needed:**
  1. CV surge-hour MAE at least **€2.0/MWh lower**;
  2. Diebold-Mariano **p < 0.05** on the surge hours (daily-averaged absolute loss);
  3. overall CV MAE at most **€0.10/MWh worse** (it may be better).
- **Several pass:** the lowest CV surge-hour MAE wins. Two candidates, so a false pass is possible.
- **Stage 2, needed before production changes:** production now runs the wind/solar-estimated ensemble (`wx_ws`, schema 3)
  with live inputs, not the ensemble in `phase1_predictions.csv`. The winner is refitted the same way on the `wx_ws` CV
  predictions under the `live` scenario (`python -m src.experiments.live_res_forecast --candidate wx_ws`) and must pass the
  same three-part rule there. Only then is it added to the daily forecast, fitted on the forecasts logged so far.

## Reported only (never used to decide)
- Overall bias and skill, surge-hour bias and skill, the fitted `b` per month (`tail`).
- Holdout Aug - Oct 2026 and the October surge (looked at many times before, so not an untouched test).
- The live record stays the clean test: an adopted layer is judged there after about 30 live days.

## Result (added after the run, 6 December 2026)
Stage 1 on `reports/phase1_predictions.csv` (`ada4`), CV Jul 2024 - Jul 2026 (`reports/surge_recal.csv`,
`reports/surge_recal_choice.json`):

| Variant | Overall MAE | Surge-hour MAE | Surge-hour bias | DM p (surge hours) | Passes |
|---|---|---|---|---|---|
| `base` | 21.35 | 91.69 | −77.0 | — | — |
| `iso` | 21.52 (+0.18) | 90.51 (−1.19) | −70.4 | 0.48 | no (all three parts fail) |
| `tail` | 21.44 (+0.10) | 91.22 (−0.47) | −73.3 | 0.80 | no (surge gain and p fail) |

**None passed; production is unchanged; stage 2 is not run.** Reported only: in the holdout Aug - Oct 2026 `tail` cut the
surge-hour error by €6.2 (p 0.005) for +€0.17 overall, and by €7.9 in October; those months were inspected before, so
they cannot decide. The fitted slope `b` fell slowly from about 0.16 to 0.14 over 2026 (`reports/surge_recal_fits.csv`).
