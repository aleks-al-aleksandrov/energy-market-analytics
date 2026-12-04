# ADR-0001: Daily run reliability, input vintages and where the data lives

**Status:** Accepted
**Date:** 2026-12-04
**Deciders:** Aleks Aleksandrov (owner)

## Context

The live track record (forecasts committed before the 12:00 CET gate closure) is the project's only untouched test. Between
27 November and 4 December 2026, five of nine delivery days did not count:

| Day | What happened | Root cause |
|---|---|---|
| 28-30 Nov | Runs started 16:40-20:54 UTC | GitHub started the scheduled job 8-12 hours late |
| 1 Dec | Forecast about EUR 100/MWh too low | ENTSO-E had not published 28-30 Nov prices; the gap went unnoticed |
| 2 Dec | No forecast | Late schedule |
| 4 Dec | Finished 10 minutes after gate closure | Dependabot CI caches pushed the repository past GitHub's 10 GB cache limit; data and models were evicted; cold start took 3.5 h |

Forces:

* **Cost:** everything must stay free. The owner pays for Google One / AI Pro, which does not include Google Cloud.
* **Scale:** about 20 MB of raw data, one zone, one run a day, a few thousand rows of logs. No scale problem exists.
* **Honesty:** back-tests must use only what was known at gate closure. Today the cache stores the latest value of every
  input, not when it was first published, so a late or revised value is invisible after the fact.
* **People:** one maintainer, interview in preparation. Every moving part is a part to explain and to keep running.

## Decision

1. **Scheduling:** keep GitHub Actions as the runner. Add an **external trigger** (cron-job.org, free) that calls GitHub's
   `workflow_dispatch` API at fixed times; GitHub's own crons stay as a backup. A dispatched run respects the schedule guard
   (it stops if tomorrow's live forecast already exists) unless it is started with `force`.
2. **State:** Parquet files stay the source of truth. Actions cache is the fast path; the `pipeline-state` pre-release is the
   durable copy (done in 3f6d7ac). No database is introduced now.
3. **Input vintages:** every run records, for the inputs it used, the value and the time it was **first seen**, and every
   later **revision** (`reports/input_vintage.csv`). A gap or late publication becomes a logged fact instead of a guess.
4. **Measurement before fixes:** a fixed-window **scorecard** with MAE, RMSE, bias, skill vs naive and **spike error** (MAE on
   the most expensive 5 % of hours of each window), for the back-test and for every live model version.
5. **BigQuery:** deferred, not rejected. It becomes a read-only mirror (never the source of truth) once a Google Cloud billing
   account with a USD 1 budget alert exists. Nothing in the forecast path may depend on it.

## Options considered

### Scheduling

| Option | Complexity | Cost | Reliability | Notes |
|---|---|---|---|---|
| A. GitHub cron only (status quo, 3 schedules + guard) | Low | Free | **Poor**: 8-12 h delays, whole days skipped | Already failed twice |
| **B. External trigger (cron-job.org) + GitHub crons as backup** | Low | Free | Good: dispatch starts within seconds | Needs a fine-grained token scoped to Actions on this repo |
| C. Google Cloud Scheduler -> dispatch | Medium | Free tier (3 jobs) | Good | Needs a billing account and a card |
| D. Windows Task Scheduler on the owner's laptop | Low | Free | Only when the laptop is on | No third party |
| E. Move the run to Cloud Run Jobs | High | Free tier, card | Good | Re-platforming for a 10-minute job |

**Chosen: B.** Same reliability as C without a billing account; the token is limited to one repository and one permission
and can be revoked at any time. D is the fallback if the owner prefers no third party.

### State and storage

| Option | Complexity | Cost | Fit at 20 MB |
|---|---|---|---|
| Actions cache only (status quo before 3f6d7ac) | Low | Free | Evicted on 3 Dec |
| **Parquet + cache + pre-release backup** | Low | Free | Good |
| DuckDB over the Parquet files | Low | Free | Good for SQL, no server |
| BigQuery | Medium | Free under limits, card required for permanent tables (sandbox deletes after 60 days) | Oversized now, valuable as a skill and for Looker Studio |
| Managed Postgres (Supabase etc.) | Medium | Free tier pauses when idle | No benefit over files |

**Chosen:** Parquet + cache + pre-release now; DuckDB when SQL is needed; BigQuery as an optional mirror.

## Trade-off analysis

The failures were all **orchestration and data-timing** problems, not storage-capacity problems, so the fix targets the
trigger and the record of what was known when. A database would add a service, credentials and a failure mode without
fixing any of the four incidents. The external trigger adds one third party, but it only holds a token that can start a
workflow in this repository; it cannot read code or secrets.

## Consequences

* Easier: every scheduled day starts on time; manual starts and external starts cannot create duplicate forecasts; a late
  ENTSO-E publication or a revision is visible in the vintage log; each model change is judged on spikes as well as averages.
* Harder: one more account (cron-job.org) and one token to rotate (set an expiry of at most a year).
* Revisit: BigQuery once a billing account exists or when a second zone is added; a point-in-time back-test once the
  vintage log covers several months.

## Action items

1. [x] Durable backup of data and models (pre-release `pipeline-state`), CI caches on main only, grouped Dependabot (3f6d7ac)
2. [x] `workflow_dispatch` respects the guard unless `force` is set
3. [x] Input vintage log (`src/vintage.py`, `reports/input_vintage.csv`)
4. [x] Fixed-window scorecard with spike error (`src/scorecard.py`, `reports/scorecard.csv`), shown in Model Lab
5. [ ] Owner: create the fine-grained token and the cron-job.org jobs (`docs/ops/external-trigger.md`)
6. [ ] Check the first run that writes `pipeline-state`
7. [ ] Later: BigQuery mirror (ADR-0002) once billing with a budget alert exists
