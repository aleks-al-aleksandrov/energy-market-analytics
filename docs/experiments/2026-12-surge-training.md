# Pre-registration: surge-focused training (ADR-0002, item 3)

**Written:** 2026-12-04, before any result was computed. This file is committed before `src/experiments/surge_training_experiment.py`
runs, so the git history shows the rules came first.

## Why
- **The problem:** over 22 live days the production ensemble is 8 % better than "same hour yesterday" overall but 26 % worse
  on the most expensive hours (back-test: +15 %). On 3 Dec 2026 it was €226/MWh too low on average against a €478 day.
- **What already failed:** new inputs (surge signals, `docs/experiments/2026-12-surge-signals.md`), daily-level corrections
  (`src/experiments/level_experiment.py`) and band variants (`docs/experiments/2026-12-band-volatility-tail.md`). The band test showed
  that the gap is in the point forecast.
- **Hypothesis A (recency):** the model averages over regimes; weighting recent training rows more lets it follow the current
  price regime, including its surge size.
- **Hypothesis B (two-step):** a model trained on all hours is pulled towards ordinary hours. A second model trained only on
  surge hours, blended in by the probability of a surge, can forecast the size of a surge when one is likely.

## Earlier result that bounds hypothesis A (disclosed)
Recency weighting with a **90-day** half-life was tested in the October robustness experiment (`src/robust_experiment.py`,
README "The October problem"): CV MAE 23.40 against 22.84 for the baseline, and clearly worse on the holdout. A 90-day
half-life cannot meet the overall-MAE guard below, so it is not re-run. This registration tests milder half-lives only.

## Candidates (fixed now)

All candidates use the production LightGBM features (`feature_columns()`), so every input is known at gate closure.

| Variant | What changes against `base` |
|---|---|
| `base` | production LightGBM member: tuned parameters (`models/lgbm_best_params.json`), all training rows weighted equally |
| `rw180` | same model, training rows weighted 0.5^(age / 180 days), age counted from the newest training row (`models.Recency`) |
| `rw365` | half-life 365 days |
| `rw730` | half-life 730 days |
| `mix` | `base + p × (S − base)`, where **S** is a surge model and **p** a surge probability, both refit with `base` every month |

**`mix` in detail (fixed now):**
- **Surge label:** the production spike definition, level-relative: price minus the D-1 daily mean above the 95th percentile of
  that excess in the training rows of that refit (`ml_plus.fit_spike_model`). The threshold uses training rows only.
- **S:** a level-adjusted LightGBM (`models.LevelAdjusted`: target = price − D-1 daily mean, so it can reach levels above the
  training range) trained **only on the surge-labelled training hours**, with the library defaults (`make_lgbm()`, not the
  tuned parameters, which were tuned on all hours).
- **p:** a LightGBM classifier on the same label and features, **without class balancing**, so that p is a probability (the
  production spike classifier balances classes and over-states p; a blend needs a probability).
- No tuning of the blend after results: p enters as it comes, with no threshold, power or cap.

## Test
- **Scheme:** monthly refit, expanding window (`evaluate.walk_forward`), as in every earlier feature and model test.
- **CV months:** 2024-07 to 2026-07, fixed by date.
- **Surge hours (for the rule):** the most expensive 5 % of CV hours by published price, the scorecard's spike-hour metric
  (`src/scorecard.py`). This is a different definition from the surge label used to train `mix` (that one is level-relative
  and uses training rows only); the evaluation definition is the one the live scorecard reports.
- **Rule (ADR-0002), per variant against `base`, all three needed:**
  1. CV surge-hour MAE at least **€2.0/MWh lower**;
  2. Diebold-Mariano **p < 0.05** on the surge hours (absolute loss, averaged per day over that day's surge hours; days
     without a surge hour drop out);
  3. overall CV MAE at most **€0.10/MWh worse** (it may be better).
- **Several pass:** the lowest CV surge-hour MAE wins. Four variants are tested, so a false pass is possible; a pass is stage 1
  only.
- **Stage 2, needed before production changes (a separate run, reported separately):** the winner is applied to the adaptive
  ensemble (for `rw*`: every tree and linear member gets the weights; for `mix`: the ensemble's output is the `base` of the
  blend) and must pass the same three-part rule against the production ensemble on the same CV months. If both a recency
  variant and `mix` pass stage 1, their combination is a stage-2 candidate, disclosed as such.

## Reported only (never used to decide)
- Overall CV MAE, bias, skill; surge-hour skill; mean p on surge hours and on other hours (`mix`).
- Holdout Aug-Oct 2026 and the October surge (looked at many times before, so not an untouched test).
- November 2026, the newest complete month (a backtest, not the live record).
- The live record stays the clean test: any adopted change is judged there after about 30 live days.

## What is not in this registration
- Ensemble weights (3e) and solar bias (3c): their own registrations.
- No new candidates after the first results unless disclosed as added later.

## Follow-up after the run (display only, not part of the registration)
Added on 4 December 2026, after the results were known. It decides only whether the two-step model's surge price `S`
could be shown as an "if it spikes" figure next to the forecast; no model or rule changes. Hours with surge probability
`p` of at least 10 % (the dashboard's medium level), from `data/processed/surge_training_preds.parquet`
(`python -m src.experiments.surge_training_experiment --scenario-check`, `reports/surge_scenario_check.csv`):

| Window | Flagged hours | Share that surged | `S` error when surged | Forecast error when surged | `S` too high when not |
|---|---|---|---|---|---|
| CV Jul 2024 – Jul 2026 | 1,954 | 45 % | €66.5 | €70.1 | €94.0 |
| Holdout Aug – Oct 2026 (reported) | 327 | 36 % | €53.6 | €31.0 | €102.3 |
| Nov 2026 (reported) | 104 | 26 % | €107.7 | €67.2 | €184.7 |

Not shown: `S` is barely better than the forecast on CV hours that surged, far too high on flagged hours that did not, and
worse than the forecast in the recent months even when a surge came.
