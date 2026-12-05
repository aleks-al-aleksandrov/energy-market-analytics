# ADR-0002: Improvement roadmap after the live alarm (December 2026)

**Status:** Accepted
**Date:** 2026-12-04
**Deciders:** Aleks Aleksandrov (owner, single user)

## Context

* **Where the model is weak:** over 22 live days the production ensemble is 8 % better than the naive baseline (95 %
  interval −14 % to +28 %; back-test 26 %). The weakness is surges: on the most expensive hours live skill is −26 %, against
  +15 % in the back-test. Three pre-registered tests this month (surge inputs, level corrections, band variants) found no fix,
  and the band test showed that no band built from past errors reaches surges: the gap is in the point forecast.
* **What the owner needs:** the app now has one user, who wants the forecast's value without opening the app every day, and a
  clear view of what the forecast is worth in euros.
* **Constraints (unchanged from ADR-0001):** free tools only; one maintainer; Parquet files and `reports/` stay the source of
  truth; every model change is decided on walk-forward CV months under a rule committed before the run; holdout and live
  results are reported only.

## Decision

Six work items, in this order. Each lands as its own commit; model items each get a pre-registration first.

| # | Item | Kind | Changes |
|---|---|---|---|
| 1 | **Live battery profit tracker** | reporting | `src/live_battery.py` settles a 1 MW / 2 MWh battery scheduled on each live forecast at the published prices, against the naive schedule and perfect foresight; Battery page section |
| 2 | **Morning summary** | delivery | `src/morning_brief.py` writes `reports/morning_brief.md` in the daily run; the workflow posts it as a comment on one pinned "Daily brief" issue (GitHub notifies the owner), and to Telegram when the owner adds a bot token |
| 3 | **Surge-focused training** | model, pre-registered | recency-weighted training and a two-step model (surge model blended by the spike probability), judged on CV spike error with an overall-MAE guard |
| 4 | **ENTSOG gas flows** | data, then pre-registered test | daily physical flows at Bulgaria's entry points (public API, no key); ingested and logged first, tested as a feature under its own registration |
| 5 | **DuckDB analytical store** | engineering | `src/warehouse.py` builds a read-only DuckDB file from `reports/` and the raw cache, with views for the live record; never written by the forecast path |
| 6 | **Daily-run wiring** | ops | items 1, 2 and 5 run in the daily workflow after the forecast is published; a failure in them never blocks the forecast |

## Options considered

### Morning summary channel

| Option | Cost | Setup by owner | Reliability | Chosen |
|---|---|---|---|---|
| GitHub issue comment (bot) | free | none | same runner as the forecast | **yes (default)** |
| Telegram bot | free | create bot, add 2 secrets | good | optional, off until secrets exist |
| E-mail via SMTP | free tier | an SMTP account and app password | spam filters | no |

### Where the analytical store lives

| Option | Fits ADR-0001 | Cost | Chosen |
|---|---|---|---|
| DuckDB file rebuilt from Parquet/CSV | yes: derived, read-only | free, in-process | **yes** |
| DuckDB as the source of truth | no: second writer, migration risk | free | no |
| BigQuery mirror | yes (ADR-0001 deferred it) | needs billing | still deferred |

### Surge item: what decides adoption

The usual point-forecast rule (CV MAE at least 0.1 lower and DM p < 0.05) can reject a model that fixes surges but is neutral
elsewhere. The surge registration therefore fixes its own rule before the run: CV spike-hour MAE at least €2/MWh lower with
DM p < 0.05 on those hours, **and** overall CV MAE at most €0.10/MWh worse. The rule is written in
`docs/experiments/2026-12-surge-training.md` and committed before any result exists.

## Consequences

* **Easier:** the owner sees tomorrow's price, the alarm and yesterday's result every morning without opening the app; the
  forecast's value is stated in euros on live days, not only in the back-test.
* **Harder:** two more steps in the daily run (kept non-blocking); one more optional secret pair (Telegram).
* **Revisit:** BigQuery stays deferred; ENTSOG becomes a feature only if its registration passes; the live record needs about
  30 scored days (mid-to-late December) before the surge work can be judged live.

## Action items
1. [x] `src/live_battery.py`, tests, Battery page section (first reading: 52 % of perfect foresight over 22 live days, back-test 89 %)
2. [x] `src/morning_brief.py`, tests, workflow step, Telegram option documented
3. [x] `docs/experiments/2026-12-surge-training.md` committed, then `src/experiments/surge_training_experiment.py` run: none passed, production unchanged
4. [x] `src/entsog.py` ingest with tests and a revision log; registration `docs/experiments/2026-12-gas-flows.md`, run by `src/experiments/gas_experiment.py`: did not pass, flows stay logged
5. [x] `src/warehouse.py` with tests; its SQL live record matches the dashboard (22 days, MAE 49.7 vs naive 54.0)
6. [x] Workflow wiring, README, Model Lab decision rows
