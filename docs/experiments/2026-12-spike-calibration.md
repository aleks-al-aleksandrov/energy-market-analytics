# Pre-registration: is the spike probability a probability? (December 2026)

**Written:** 2026-12-04, before any result was computed. Committed before `src/experiments/spike_calibration.py` runs.

## Why
- The app, the Trader Brief and the morning brief show a "spike probability" per hour. It comes from a LightGBM classifier
  trained with **balanced class weights** (`models.make_lgbm_classifier`): spike hours, 5 % of the data by definition, are
  weighted 19 times more. That helps ranking, but it pushes the number up, so "40 %" may mean a spike in far fewer than 40 %
  of such hours.
- The pages also disagree on what "high" means: Forecast uses 20 % / 50 %, the Trader Brief 8 % / 20 %, the hour dial 10 %.

## Event (unchanged)
Production's level-relative spike: price minus the D-1 daily mean above the 95th percentile of that excess in the training
rows (`ml_plus.classifier_walk_forward`, kind `spike_rel`).

## Candidates (fixed now)

| Candidate | What it is |
|---|---|
| `balanced` | production: LightGBM classifier with balanced class weights |
| `balanced_prior` | the same model's probability corrected for the weighting: odds multiplied by n1 / n0 of its training rows (ranking unchanged) |
| `plain` | the same classifier without class weights |

## Test
- **Scheme:** monthly refit, expanding window, CV months 2024-07 to 2026-07, as in every other test.
- **Score:** Brier score (mean squared error of the probability). Log loss, ROC AUC, average precision and a reliability
  table (predicted vs observed rate by probability band) are reported.
- **Rule:** the candidate with the lowest CV Brier score replaces `balanced` if it beats it with Diebold-Mariano p < 0.05
  (squared error, daily blocks). Otherwise production is unchanged.
- **If a calibrated candidate is adopted,** the risk levels shown everywhere become: low below 10 % (up to twice the 5 %
  base rate), medium 10 % to 30 %, high 30 % and above. **If not,** the Forecast page's levels (20 % / 50 %) are used
  everywhere. Either way, one shared function sets the level on every page and in the morning brief.

## Reported only
Holdout Aug-Oct 2026 and November 2026 (not untouched), and the 22 live days.
