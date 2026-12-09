# ADR-0004: Evaluation protocol: live band scores and shadow-first decisions (December 2026)

**Status:** Accepted
**Date:** 2026-12-09
**Deciders:** Aleks Aleksandrov (owner, single user)

## Context

The project takes every model decision by a rule written before the result, on the walk-forward CV months (Jul 2024 – Jul
2026). Holdout and live results are reported only. One registration (`docs/experiments/2026-12-shadow-forecasts.md`) lets
live shadow days decide, for two named candidates. Two gaps showed up in December 2026:

* **The CV months miss this winter's regime.** Bulgaria now clears with Romania and Hungary in regional surges (3 Dec: BG
  478, RO 525, HU 560 €/MWh). The pooled regional study (`docs/experiments/2026-12-pooled-regional.md`) shows the result:
  CV −€0.26/MWh but not significant (no pass), Nov 2026 +€4.2 worse, the December surge days €25–35 better. CV and recent
  months disagree. More CV rules cannot settle that, and recent months cannot decide without searching until something
  passes.
* **The band is judged by coverage alone.** Coverage rewards a wide band: a band wide enough always holds 100 %. Over the
  27 live days to 8 December the band held 63 % of hours against the 80 % target (23 % below, 14 % above), but nothing
  measured whether it was also sharper than a trivial band.

## Decision

### 1. Live band scores (reported, every day)

`src/track_record.py` adds these columns to `reports/live_track_record.csv` for every live day, recomputed from
`forecast_log.csv` on each run:

| Column | Meaning |
|---|---|
| `interval_score` | Interval (Winkler) score of the 80 % band: width + 10 × how far the price landed outside it. Proper for central intervals (Gneiting & Raftery 2007); lower is better. It equals 10 × (`pinball_10` + `pinball_90`). |
| `pinball_10`, `pinball_90` | Pinball loss of each edge (lower edge at 0.1, upper at 0.9). |
| `below_10`, `above_90`, `band_width` | Calibration per side (target 10 % each) and sharpness. |
| `interval_score_naive`, `coverage_naive`, `band_width_naive` | The same for a **naive benchmark band**. |

**Naive band (fixed here, before any live comparison was computed):** the price at the same hour yesterday, widened by
the 10th and 90th percentiles of that rule's errors (price − price 24 h earlier) in the same market hour over the previous
**90** delivery days (historical simulation, the standard EPF interval benchmark). Day D−1's prices are published on D−2,
so every input is known at gate closure.

`readmodels.band_record` gives the hour-weighted record (same included days as the live record, the model and the naive
band on the same days), and the Forecast page shows it next to the coverage figure.

**Why not CRPS:** production publishes three quantiles (P10, centre, P90). A CRPS needs the whole predictive distribution;
from three points it would be a coarse approximation and is not reported. A candidate that publishes more quantiles can be
scored on CRPS in its own registration.

### 2. Shadow-first decisions for new candidates

Every new candidate (from `docs/research/2026-12-improvement-research.md` on) is registered once, with two arms:

1. **CV arm, as now.** A candidate that passes its CV rule is adopted by it, as before.
2. **Shadow arm, from the first daily run after the registration.** A candidate that fails its CV rule enters the shadow
   unless it is **significantly worse on CV** (overall MAE higher with Diebold-Mariano p < 0.05): a candidate shown worse
   over two years does not get to win on a few recent weeks. The shadow runs next to production, unpublished, and is
   judged once, at a day count fixed in the registration (default 60 counted days).
3. **Rules on shadow days:** the ADR-0002 surge rule (surge-hour MAE at least €2.0/MWh lower, DM p < 0.05 on those hours,
   overall MAE at most €0.10/MWh worse) or the point rule (MAE at least €0.10/MWh lower, DM p < 0.05). The registration
   names which routes apply. A band candidate is judged on the interval score: lower with DM p < 0.05 on the daily
   interval-score differences, and each side's miss rate within 5 points of 10 %. Band candidates can be scored from the
   raw quantiles already logged in `reports/band_log.csv`, so they need no extra daily compute.
4. **Holm correction:** all p-values of one registration (every candidate and every route) are adjusted together
   (`src.evaluate.holm`, `shadow.Registration(holm=True)`). Two candidates with two routes each are four tests.
5. **Running numbers never move the decision date**, as in the December 2026 registration.

**Power, stated plainly:** 60 live days can confirm only large effects, such as a different behaviour in surges. A small,
broad improvement (tenths of a euro) can only be shown on the two CV years, so the CV arm stays.

### 3. What does not change

* The December 2026 shadow registration (`mix`, `gas_lgbm`) keeps its rules exactly: no Holm correction, decision at 60
  counted days. `shadow.verdict` was generalised (registrations, routes, per-registration day counting, Holm); its output
  for that registration was checked to be identical to the old code on the logged shadow days.
* The automatic CV adoption of optional feature groups in `run_all`, the live alarm and its rules.
* Live results outside a registered shadow stay reported only.

## Consequences

* **Easier:** a band change can be judged on calibration and sharpness together, against a benchmark anyone can rebuild.
  A near-miss on CV gets a clean, prospective test instead of a re-run on the same months with a changed rule.
* **Harder:** each shadow candidate costs daily compute (the daily run's shadow step has a 900 s budget) and two months of
  waiting. Holm makes passing harder when several candidates are registered together; register only what is worth it.
* **To revisit:** the 90-day naive window and the 60-day default after the first registration under this ADR decides;
  CRPS once a candidate publishes a full distribution.

## Action items

1. [x] Band scores in the live track record, the read model and the Forecast page (this change).
2. [x] `shadow.Registration` with routes, per-registration day counting and Holm; tests.
3. [ ] First registration under this protocol: pooled BG + RO + HU training as a shadow (it failed CV but is not
       significantly worse there: CV −€0.26, p 0.12).
4. [ ] Hour- and side-conditional band as a band candidate, scored from `band_log.csv`.
