# Pre-registration: surge signals (Step 3a and 3b)

**Written:** 2026-12-04, before any result was computed. This file is committed before the experiment runs, so the git
history shows the rules came first.

## Why
- **The problem:** the live forecast misses price surges. On the most expensive 5 % of live hours it is worse than "same
  hour yesterday" (spike skill -26 %, against +15 % on CV; `reports/scorecard.csv`).
- **The example:** on 3-4 Dec 2026 BG cleared at about EUR 480/MWh, and RO/HU at EUR 490-557, while the forecast was far
  lower.
- **Hypothesis 3a:** a regional "tightness" signal (yesterday's neighbour price levels, their jump against the past week,
  coupling) warns of a surge.
- **Hypothesis 3b:** the generation mix two days back (nuclear and lignite availability, gas, hydro use) and the hydro
  reservoir level say how much cheap supply is left.

## Candidates (fixed now)

Every feature is known at gate closure (12:00 CET on D-1) for delivery day D.

| Variant | Adds to the production feature set | Information used |
|---|---|---|
| `base` | nothing (production LightGBM features) | - |
| `stress` | 7 features: highest neighbour D-1 daily mean; highest neighbour D-1 daily max; neighbour momentum (mean of RO/GR/HU D-1 means minus their 7-day means); BG momentum (D-1 mean minus 7-day mean); spread of the neighbour D-1 means (max minus min); share of D-1 hours coupled with RO; share coupled with GR (coupled = within EUR 1) | Day-ahead prices up to D-1 (published on D-2) |
| `genmix` | 8 features from actual generation, daily means of D-2: nuclear, lignite, gas, hydro reservoir, run-of-river, storage; nuclear and lignite as a share of their own 30-day maximum (an outage signal) | ENTSO-E actual generation, published about 1 h after real time, so all of D-2 is known |
| `hydro` | 2 features: reservoir and hydro storage level (the newest weekly value published at least 14 days before D) and its change over 4 weeks | ENTSO-E weekly reservoir report (published 3 working days after the week; 14 days is a safe lag) |
| `all` | `stress` + `genmix` + `hydro` | as above |

## Test

- **Model:** the production LightGBM member with its tuned parameters, monthly refit, expanding window (`evaluate.walk_forward`). This is
  how every earlier feature group was tested.
- **CV months:** 2024-07 to 2026-07, fixed by date (not "all but the last three months", which would now move August
  into CV).
- **Rule, per variant, against `base`:** CV MAE at least EUR 0.1/MWh lower **and** Diebold-Mariano p < 0.05 (daily
  blocks, absolute loss).
- **Several variants pass:** the lowest CV MAE wins. Four variants are tested, so one false pass is possible at 5 %; that is
  why a pass is only stage 1.
- **Stage 2, needed before production changes:**
  - the winner goes into the full adaptive ensemble (LightGBM, Ridge and level-adjusted LightGBM all get the features) and must
    beat the production ensemble under the same rule on the same CV months;
  - stage 2 is a separate run, reported separately.

## Reported only (never used to decide)
- **Spike MAE on CV:** MAE on the top 5 % of hours, the scorecard metric.
- **Holdout Aug-Oct 2026 and the October surge:** looked at many times before, so not an untouched test.
- **November 2026, the newest complete month:** a backtest with the same refit scheme, not the live record.
- **Live record:** stays the clean test. Any adopted change is judged there after about 30 live days.

## What is not in this registration
- **Solar bias (3c), recency weighting (3d), ensemble weights (3e):** each gets its own registration later.
- **No new candidates after the first results** unless they are disclosed as added later.
