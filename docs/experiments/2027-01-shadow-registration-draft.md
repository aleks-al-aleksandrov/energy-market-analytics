# DRAFT: second shadow registration under ADR-0004 (C1 and C3)

**Status: proposed, not registered.** Written on 2026-12-10, unattended; the owner answered its four questions the same
day (recorded at the end) and the candidates and blocks below follow those answers. Nothing here runs,
and nothing is in `docs/experiments/registry.json`. It becomes a registration only when the owner edits it (or accepts it as
it is), changes the status line to "Registered" with the date, and commits that before any CV or shadow result for these
candidates is computed. Until then no number in this file was computed for these candidates.

## Why one registration for both candidates
ADR-0004 asks for every new candidate to be registered once, with a CV arm and a shadow arm, and for all p-values of one
registration to be Holm-adjusted together. Registering them one at a time would give each a full 5 % and
let the same live days be reused. One registration keeps the error rate honest; the price is power (below).

## Candidates (proposed)

| Id | Plan | Candidate | Compared with | Daily compute | Routes |
|---|---|---|---|---|---|
| `pool3` | C1 | Production LightGBM member trained on BG + RO + HU rows, exactly as `docs/experiments/2026-12-pooled-regional.md` | production LightGBM member | one extra fit at each retrain, one prediction a day | point, surge |
| `band_hs` | C3 | Adaptive band with separate offsets per side and per day part (night 22–06, morning 06–10, midday 10–17, evening 17–22, Sofia time), same γ as production | production band | none: rebuilt from `band_log.csv` | band |

Routes are the ADR-0004 rules, unchanged: **point** (MAE at least €0.10/MWh lower, DM p < 0.05), **surge** (surge-hour MAE at
least €2.0/MWh lower, DM p < 0.05 on those hours, overall MAE at most €0.10/MWh worse; surge hours = the most expensive 5 %
of the counted days), **band** (interval score lower with DM p < 0.05 on daily differences, each side's miss rate within
5 points of 10 %).

**Holm family:** three tests (`pool3` point, `pool3` surge, `band_hs`), adjusted together. These are ADR-0004 action items 3
and 4. QRA (C2) and online aggregation (C4) are left out to keep power; C5 is not added.

**Day parts:** the project had no fixed day-part definition. These follow what the pages show: night as on the clock dial
(`app/signature.py`, 22–06), evening and midday as in the Trader Brief, morning as the hours between.

## CV arm (runs first, after this is registered)
- `pool3`: already run (CV −€0.26/MWh, not significant, slightly worse on surge hours). It failed its CV rule and was not
  significantly worse, so it goes straight to the shadow arm. Its CV numbers are not re-run.
- `band_hs`: scored on the walk-forward CV months (Jul 2024 – Jul 2026), rebuilding the adaptive band from the production
  forecasts and prices in `reports/phase1_predictions.csv` (`split == "cv"`). If it passes the band route there it is adopted
  by the CV arm, as before. One that fails but is not significantly worse enters the
  shadow arm; one significantly worse (DM p < 0.05 in the wrong direction) stops.

## Shadow arm
- From the first daily run after registration, logged before gate closure next to `mix` and `gas_lgbm`
  (`reports/shadow_log.csv`, a new `Registration` in `src/shadow.py` with `holm=True`).
- **Decision at 60 counted days**, expected about mid-March 2027 if registered in mid-January. Running numbers never move
  the date.
- Days left out of the live record are left out here too.

## Power, stated plainly
With three Holm-adjusted tests, the smallest p-value has to be below about 0.017. Sixty days can confirm only large effects: for
`pool3` a surge-day improvement of the size seen on 1–7 December (€25–35/MWh) would pass; a broad tenth-of-a-euro gain
would not. The band candidate is the most likely to pass, because the current band's failure is large and one-sided
(27 % of night hours below it).

## The owner's answers (10 Dec 2026)
1. Candidates: only the two ADR-0004 action items, `pool3` and `band_hs`.
2. C5: not added; `pool3` stays as pre-registered in December.
3. Day parts for `band_hs`: night 22–06, morning 06–10, midday 10–17, evening 17–22 (Sofia time), confirmed by the owner
   on 10 Dec 2026. (First chosen as "the live-alarm blocks"; the live alarm has none, so they were written from the pages.)
4. About two extra minutes in the daily shadow step for `pool3`: accepted.
