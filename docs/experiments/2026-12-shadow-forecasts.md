# Pre-registration: shadow forecasts on live days (December 2026)

**Written:** 2026-12-04, before the first shadow forecast exists. Committed before `src/shadow.py` logs anything.

## Why
Two candidates failed their CV rules but did better on the recent months that cannot decide anything (inspected before):
- **Two-step surge blend** (`docs/experiments/2026-12-surge-training.md`): CV surge-hour error −€4.8 (p 0.40), overall +€0.73;
  holdout surge-hour error −€8.2, October surge −€9.7.
- **ENTSOG gas inputs** (`docs/experiments/2026-12-gas-flows.md`): CV −€0.04 (p 0.65); October surge −€1.5 overall,
  November −€1.7 overall.

Re-testing them on the same months with a changed rule would be searching until something passes. Instead, they run next
to production every day from now on, on data that does not exist yet, and are judged by a rule fixed today.

## Why a decision on live days is allowed here
The project's rule is that holdout and live results are reported only, because they had been looked at before a decision.
Shadow days are different: every one of them lies after this registration, the candidates and the rule are frozen, and
nothing is tuned on them. That makes them a prospective test, the cleanest one available. This registration is the only
place where live results can change production, and only for these two candidates.

## Shadows (fixed now)

| Shadow | Compared with | What it is |
|---|---|---|
| `mix` | production forecast (the adaptive ensemble) | ensemble + p × (S − ensemble): S = level-adjusted LightGBM trained on surge-labelled hours, p = surge probability from an unweighted LightGBM classifier; the stage-2 form registered for the two-step model |
| `gas_lgbm` | production LightGBM member | LightGBM with the production features plus `gas_demand`, `gas_demand_anom`, `gas_storage_net` (gas day D-3), same tuned parameters |

- **Training:** on the same rows as the production bundle (up to its `trained_until`), refit whenever production is refit.
- **Logging:** `reports/shadow_log.csv`, written in the daily run right after the production forecast. A shadow forecast
  counts only if it was made before gate closure (12:00 CET on D-1), and the first one per hour is kept.
- **Scoring:** published prices; the days left out of the live record (missing input prices) are left out here too.
  `reports/shadow_scores.csv` (per day) and `reports/shadow_summary.json`.

## Decision (fixed now)
- **When:** at the first **60 counted shadow days**, expected around early February 2027. Not earlier, whatever the
  running numbers show.
- **Surge hours:** the most expensive 5 % of hours of those 60 days.
- **`mix` replaces the production forecast** if, against production: surge-hour MAE at least **€2.0/MWh lower**, DM
  p < 0.05 on those hours, and overall MAE at most **€0.10/MWh worse** (the ADR-0002 surge rule).
- **`gas_lgbm` goes into every ensemble member** if, against the production LightGBM member, it passes either the point rule
  (MAE at least €0.10/MWh lower, DM p < 0.05) or the surge rule above.
- Otherwise production is unchanged and the shadow stops.

## Reported while collecting
Running counts and errors are shown in Model Lab, labelled as collecting. They do not move the decision date.
