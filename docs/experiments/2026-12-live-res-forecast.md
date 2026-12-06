# Pre-registration: live forecasts without tomorrow's wind/solar forecast (December 2026)

**Written:** 2026-12-05, before any result was computed. Committed before `src/experiments/live_res_forecast.py` runs.

**Disclosure:** before this commit, a timing smoke test of the study code ran on one CV month (March 2026, candidates
`keep`, `no_ws`, `lag_ws`) and printed each member's MAE for that month. The text below, the rule included, was written
before that run and has not been changed since; the month stays in the CV set.

## Why
- Every walk-forward back-test assumes ENTSO-E's day-ahead **wind and solar forecast for Bulgaria** for delivery day D is
  known when the forecast is made. Live, it never is: in every GitHub run from 6 November to 5 December 2026 (30 runs that
  reached the forecast step, fetches from 04:18 to 16:51 UTC) `wind_forecast` and `solar_forecast` for D were 100 % missing.
  A direct query at 15:37 UTC on 5 December returned them for 6 December, and the 11:10 UTC run on 3 December did not
  have them, so they appear between about 11:10 and 15:37 UTC: **after gate closure** (11:00 UTC in winter, 10:00 in summer).
  That is consistent with EU Regulation 543/2013, art. 14.1(d): the wind/solar forecast is due by 18:00 CET on D-1.
- The **load forecast** for D was 100 % missing in every fetch at or before 05:52 UTC (7 runs) and present in every fetch
  at or after 08:50 UTC (18 runs), except one hour: the last hour of the CET delivery day (00:00-01:00 Sofia time on D+1)
  is published with the next Sofia day, so it is always missing live. No run fetched between 05:53 and 08:50 UTC, so the
  logs cannot say when inside that window it appears (art. 6.1(b) sets the deadline at two hours before gate closure).
- The live pipeline (`src/clean.py`) then computes `residual_load_forecast = load - wind.fillna(0) - solar.fillna(0)`, so with
  wind and solar missing, **the residual load fed to the models is the load itself**, and `res_load_ratio` is 1. LightGBM
  sees a residual load that is too high by the renewables forecast; Ridge, the level-adjusted model and LEAR use it too
  (LEAR's regressor for D; D-1's residual load is complete). Missing values themselves go to LightGBM's missing branch or
  the training median (Ridge).
- The back-test therefore overstates live accuracy by an unknown amount, and a model that does not rely on this input might
  be better live.

## What a live run sees (the scenarios)
| Scenario | Inputs for delivery day D at prediction time |
|---|---|
| `asis` | everything, as in the back-test |
| `live` | a run at about 09:00 UTC: wind and solar for D missing; load for D present except the last CET hour; every derived feature recomputed exactly as the live pipeline does (residual = load) |
| `live_noload` | a run before about 06:00 UTC: also the load forecast for D missing (residual load and its derived features missing) |

History (the training rows, and D-1 for LEAR) is complete in every scenario, as it is live: a retrain sees the published
values.

## Measurement (reported, decides nothing)
The production point forecast: the adaptive ensemble (`ada4`, `src/ensemble.py`) of LightGBM, Ridge, level-adjusted
LightGBM (each refitted every 7 delivery days, expanding window, production features and tuned parameters) and LEAR,
weights 1 / MAE^2 over the previous 14 days. Trained once on complete history and predicted under each scenario.
- **Cost of the missing wind/solar:** CV MAE `live` minus CV MAE `asis` (Diebold-Mariano reported).
- **Cost of the missing load as well:** `live_noload` minus `live`.
- Also per member, and on the top 5 % of hours by price (surge hours).

## Candidates (fixed now)
All are full ensembles (every member retrained with the change), evaluated under `live`:

| Candidate | What changes |
|---|---|
| `keep` (c) | nothing: production as it is, under live inputs. **The baseline.** |
| `no_ws` (a) | drop `wind_forecast`, `solar_forecast`, `residual_load_forecast`, `res_load_ratio`, `res_load_d_mean`, `res_load_d_ramp` from the features (the load forecast stays); LEAR's residual-load regressors (D and D-1) become the load forecast |
| `lag_ws` (b1) | wind and solar for each hour of D replaced by the forecast for the same hour of D-1 (published on the afternoon of D-2, so present at every run); residual load and its derived features recomputed from that; used in training and prediction alike |
| `wx_ws` (b2) | wind and solar for D estimated from the Open-Meteo weather forecast issued on D-1 that the pipeline already ingests (the 12 `wfc_*` columns at Sofia, Dobrich and Stara Zagora, plus hour of day and month): one LightGBM regression per series (300 trees, 31 leaves, otherwise default), refitted each calendar month on all earlier months, clipped to [0, the training maximum]; rows in the first 6 months of history get no estimate (missing); residual load and its derived features recomputed from the estimate; used in training and prediction alike |

## Rule
- **Decided on the walk-forward CV months 2024-07 to 2026-07 only, under the `live` scenario.**
- A candidate replaces `keep` if its CV MAE is **at least €0.10/MWh lower** and the **Diebold-Mariano test** (absolute error,
  daily blocks, as in `evaluate.diebold_mariano`) gives **p < 0.05** with the candidate better. If several pass, the lowest
  CV MAE wins. Otherwise production is unchanged.
- If a candidate passes, the change goes into production (features and LEAR, training and live alike) with tests.

## Reported only, never used to decide
- Holdout Aug-Oct 2026 (it has been inspected many times; **not untouched**), November 2026 as far as the data goes, and
  the same tables under `live_noload`.
- The live track record itself cannot be replayed with complete inputs; it is quoted as it is.

## Not part of this decision
- **Run timing.** The recommendation for the first trigger time follows from the publication times above and is written
  up with the result; it changes no model.
- **A data bug found while reading the logs.** On the 28th-31st of a month `run_all --ingest-only` (end = today) saves the
  current month as a *complete* file when it spans at least 27 days, so `predict_next_day` never re-downloads it: the live
  runs of 28-30 November 2026 had no load, wind or solar forecast for D-1 or D at all. That is fixed as a bug, separately.
