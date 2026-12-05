# Pre-registration: a band that scales with volatility and reaches surges (Step 3, "the range")

**Written:** 2026-12-04, before any result was computed. This file is committed before the experiment runs, so the git
history shows the rules came first.

## Why
- **The problem:** over the live days the 10-90 % band held only about 61 % of prices (target 80 %), and the forecast is
  worst on the most expensive hours (live spike skill -26 %; `reports/scorecard.csv`).
- **What was already tried:** a faster adaptive step (gamma 0.05 to 0.10, adopted 2 Dec), a shorter window, bounded miss
  rates and scaling by the price level (`src/experiments/band_retest.py`), and bands built from member disagreement
  (`src/experiments/band_experiment.py`). New inputs for surges did not help either (`docs/experiments/2026-12-surge-signals.md`).
- **Hypothesis A (volatility):** a band whose width follows how much prices or errors have been moving lately keeps its
  coverage when the market turns, instead of waiting for the adaptive step to catch up.
- **Hypothesis B (upper tail):** the members disagree most on the way up; anchoring the upper edge at the highest member
  forecast lets the band reach surges that the quantile model does not.

## Candidates (fixed now)

Every variant runs through the production adaptive conformal update (ACI, gamma 0.10, 180-day window). Only the base band
or the scale of the conformal scores changes. Every input is known at gate closure for delivery day D.

| Variant | Base band | Scores divided by |
|---|---|---|
| `production` | quantile band widened to contain the ensemble forecast | 1 (absolute EUR) |
| `vol` | as production | standard deviation of hourly BG prices over the 7 days ending D-1, floor EUR 10 |
| `err` | as production | mean absolute error of the ensemble over the 7 delivery days ending D-1, floor EUR 10 |
| `upper` | upper edge = max(q90, ensemble, highest of the four members); lower edge as production | 1 |
| `upper+err` | as `upper` | as `err` |

The floors (EUR 10) were fixed before any result was seen. A dedicated upper-tail quantile model (for example a 95 %
LightGBM) needs a retrain of every walk-forward month and gets its own registration if `upper` shows promise.

## Test
- **Data:** the walk-forward CV months of the production ensemble (`reports/phase1_predictions.csv`, Jul 2024 - Jul 2026)
  with the raw quantile band (`reports/predictions.csv`), the Aug-Oct 2026 holdout and the live days logged in
  `reports/band_log.csv`. Every variant is scored on the same hours.
- **Rule (identical to the two earlier band experiments), CV months only:** a variant replaces production only if
  - its CV coverage is within 1 point of 80 %,
  - its worst 30-day CV coverage is at least 1 point better than production's,
  - its average CV width is at most 5 % wider.
  Among passing variants the best worst-30-day coverage wins.

## Reported only (never used to decide)
- **Spike hours:** coverage and the share of prices above the band on the most expensive 5 % of CV hours.
- **Holdout Aug-Oct 2026:** inspected many times before, so not an untouched test.
- **Live days:** too few (about 17 with the band logged) and the clean test for whatever is adopted. Live member forecasts
  are logged only from 3 Dec 2026; for earlier live days `upper` uses the members' back-test values for those days, which
  is disclosed and affects reporting only.

## What is not in this registration
- No new variants after the first results unless they are disclosed as added later.
