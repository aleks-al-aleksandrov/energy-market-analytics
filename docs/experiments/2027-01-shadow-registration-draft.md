# DRAFT: second shadow registration under ADR-0004 (C1–C4)

**Status: proposed, not registered.** Written on 2026-12-10, unattended, so the owner can decide quickly. Nothing here runs,
and nothing is in `docs/experiments/registry.json`. It becomes a registration only when the owner edits it (or accepts it as
it is), changes the status line to "Registered" with the date, and commits that before any CV or shadow result for these
candidates is computed. Until then no number in this file was computed for these candidates.

## Why one registration for four candidates
ADR-0004 asks for every new candidate to be registered once, with a CV arm and a shadow arm, and for all p-values of one
registration to be Holm-adjusted together. Registering the four plan items one at a time would give each a full 5 % and
let the same live days be reused four times. One registration keeps the error rate honest; the price is power (below).

## Candidates (proposed)

| Id | Plan | Candidate | Compared with | Daily compute | Routes |
|---|---|---|---|---|---|
| `pool3` | C1 | Production LightGBM member trained on BG + RO + HU rows, exactly as `docs/experiments/2026-12-pooled-regional.md` | production LightGBM member | one extra fit at each retrain, one prediction a day | point, surge |
| `band_hs` | C3 | Adaptive band with separate offsets per side and per 6-hour block (00–06, 06–12, 12–18, 18–24 Sofia time), same γ as production | production band | none: rebuilt from `band_log.csv` | band |
| `band_qra` | C2 | Quantile Regression Averaging: P10 and P90 from linear quantile regression on the four members' forecasts, fitted on the last 90 published days | production band | none: from `member_log.csv` | band |
| `boa` | C4 | Bernstein online aggregation of the four members (absolute loss, learning rate by the standard doubling trick), replacing 1/MAE² weights over 14 days | production ensemble | none: from `member_log.csv` | point |

Routes are the ADR-0004 rules, unchanged: **point** (MAE at least €0.10/MWh lower, DM p < 0.05), **surge** (surge-hour MAE at
least €2.0/MWh lower, DM p < 0.05 on those hours, overall MAE at most €0.10/MWh worse; surge hours = the most expensive 5 %
of the counted days), **band** (interval score lower with DM p < 0.05 on daily differences, each side's miss rate within
5 points of 10 %).

**Holm family:** five tests (`pool3` × 2, `band_hs`, `band_qra`, `boa`), adjusted together. `pool3` and `band_hs` are ADR-0004
action items 3 and 4; `band_qra` and `boa` can be dropped to keep power (see the owner's questions).

## CV arm (runs first, after this is registered)
- `pool3`: already run (CV −€0.26/MWh, not significant, slightly worse on surge hours). It failed its CV rule and was not
  significantly worse, so it goes straight to the shadow arm. Its CV numbers are not re-run.
- `band_hs`, `band_qra`, `boa`: scored on the walk-forward CV months (Jul 2024 – Jul 2026) from the member forecasts already
  in `reports/phase1_predictions.csv` (`split == "cv"`). A candidate that passes its route there (with the Holm adjustment
  across the three CV tests) is adopted by the CV arm, as before. One that fails but is not significantly worse enters the
  shadow arm; one significantly worse (DM p < 0.05 in the wrong direction) stops.

## Shadow arm
- From the first daily run after registration, logged before gate closure next to `mix` and `gas_lgbm`
  (`reports/shadow_log.csv`, a new `Registration` in `src/shadow.py` with `holm=True`).
- **Decision at 60 counted days**, expected about mid-March 2027 if registered in mid-January. Running numbers never move
  the date.
- Days left out of the live record are left out here too.

## Power, stated plainly
With five Holm-adjusted tests, the smallest p-value has to be below 0.01. Sixty days can confirm only large effects: for
`pool3` a surge-day improvement of the size seen on 1–7 December (€25–35/MWh) would pass; a broad tenth-of-a-euro gain
would not. The band candidates are the most likely to pass, because the current band's failure is large and one-sided
(27 % of night hours below it).

## Questions for the owner (answer before registering)
1. Keep all four, or only the two ADR action items (`pool3`, `band_hs`)? Two candidates means three tests and more power.
2. Should `pool3` also carry C5 (regional evening-ramp inputs) as a sixth test, or stay as pre-registered in December?
3. The 6-hour blocks for `band_hs`: keep, or use the four blocks of the live alarm (night, morning, midday, evening)?
4. Accept about two extra minutes in the daily run's shadow step for `pool3` (the step's budget is 900 s)?
