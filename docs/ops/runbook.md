# Runbook: the daily forecast

One page for "when X happens, do Y". Setup steps live elsewhere: the external trigger in
[external-trigger.md](external-trigger.md), the owner steps and the files the run writes in [quality.md](quality.md).
Decisions and reasons: ADR-0001 (reliability) and ADR-0003 (quality). The pipeline from source to dashboard, with
where each check sits: [architecture.md](architecture.md).

## The day, in Brussels time

| Time | What happens |
|---|---|
| ~08:50 UTC (09:50 CET) | ENTSO-E publishes Bulgaria's load forecast for tomorrow; a run before it waits and publishes nothing |
| 09:30 | **Last chance**: from here a run publishes whatever it has (gate closure minus 150 min) |
| 09:40, 10:10 | External triggers (cron-job.org); GitHub's backup crons at 09:53 / 10:13 UTC |
| 10:40 | Watchdog: opens "No live forecast for D" if tomorrow has none; closes it once it exists |
| 11:30 | Reliability deadline (98 % of the last 30 days, `reports/slo.json`) |
| 12:00 | Gate closure of the day-ahead auction; a forecast made later never counts as live |
| Monday 03:00 UTC | Weekly retrain; if GitHub skips it, the next daily run starts one after publishing (`src/model_age.py`), and a schedule that then starts late does not retrain again (`src/schedule_guard.py`) |

`python -m src.steps` prints the latest run's steps; the job summary and the failure issue show the same table.

## When X happens, do Y

| Situation | How you see it | What to do |
|---|---|---|
| No run started by 10:40 | Watchdog issue "No live forecast for D yet" | `gh workflow run next_day_forecast.yml --ref main`. If GitHub is down, the Windows Task Scheduler fallback in external-trigger.md |
| Every run fails within seconds, with no steps and no log | Annotation on the run: "The job was not started because recent account payments have failed or your spending limit needs to be increased" (21 Dec 2026) | Owner: GitHub → Settings → Billing & plans: fix the payment or raise the Actions budget. Then `gh workflow run next_day_forecast.yml --ref main`. The watchdog and the Task Scheduler fallback cannot help: they need GitHub's runners too. Only the dead man's switch (quality.md, step 2) reports this |
| A run published nothing | Manifest fact `waiting`, step output `waiting=true` | Normal before the last chance (the load forecast was not out). To publish at once anyway: add `-f force=true` |
| Backup forecast published | `model_used = naive` or `lightgbm`; a warning on the dashboard and in the morning brief | The manifest's `load models` or `source quality gates` step says why. Model problem: retrain (`-f retrain=true`). Data problem: the next run retries |
| `IntegrityError` on a model file | Failed `load models` step | On the runner: retrain. Locally: `git pull` then `python -m src.sync_state`, or `python -m src.registry --trust <path>` for a file you made |
| Models older than a week | Log line "retrain due" after publishing; a retrain run appears under Actions | Nothing: the daily run started it (A6). If it failed, dispatch with `-f retrain=true` |
| Live alarm says re-test | Issue "Live alarm: re-test needed"; the low-confidence banner on Brief, Forecast and Home | Re-test on the walk-forward CV months under a rule written first; the live record is never used to tune. The issue closes itself when the alarm says watch or ok |
| An alert leads the morning brief | Title ends "· N alerts"; lines "Alert: …" (issue comment and Telegram) | Spike risk at or above 30 %, the band reaching your price level, or a backup forecast. Price levels are optional repository variables `ALERT_PRICE_ABOVE` / `ALERT_PRICE_BELOW` (EUR/MWh); remove them to stop those alerts (H1, `src/alerts.py`) |
| Live features differ from the back-test path | Manifest fact `parity_differ` above 0 (`parity_days` counts the days checked, `parity_defects` names what the rule calls a defect); `reports/parity.csv` lists each feature, the hours that differ and the largest gap | Rebuild the day locally (`python -m src.parity` prints the latest rows). An input outside the as-of record that was revised (older history: a price more than 7 days back, the weather archive) explains it: note it. Otherwise the live path builds the feature differently: a bug, fix it. Rule (10 Dec 2026): a feature that differs on 3 or more of the first 14 checked days is an open defect, and the owner decides whether a difference should fail the run (B2) |
| Live alarm says watch | Banner "Use with care"; `reports/live_alarm.json` gives the reason | Watch the next days. A band-score watch (D1) means the band is no better than the naive band |
| Reliability target missed | Issue "Reliability target missed" | `reports/slo.json` lists the days. The issue closes itself when the 30-day share is back on target |
| ENTSO-E down or slow | Retries in the log; `refresh inputs` or `hourly data and validation` failed | Before the last chance the run stops so a later trigger retries. From the last chance it publishes from the cached data (see the table below) |
| Prices for recent days missing | `price_gap_hours > 0` in the forecast; "Data gap" warning on the dashboard | Nothing to do: each missing hour is filled from the newest day that has it (`src/gaps.py`), and the day is left out of the live scores |
| A schema change | `registry` refuses a bundle newer than the code | Deploy the matching code, or retrain |
| CI red on a dependency | `pipeline-deps` or `security` job | `scripts/update_lock.sh -P <package>` (quality.md, "Updating Python dependencies") |

## Without one input, the run publishes ... (A4 b)

| Input (source) | Needed by | Without it |
|---|---|---|
| BG day-ahead prices, last 7 days (ENTSO-E) | every price feature | Gaps filled by persistence (`src/gaps.py`), forecast labelled with the gap hours; with no complete day at all, no model runs and the naive backup cannot either: the run fails and the watchdog opens its issue |
| Load forecast for D (ENTSO-E, ~08:50 UTC) | residual load | Waits until the last chance, then runs with it missing (`load_forecast` `live_missing` 1.0 in `reports/feature_skew.csv`); about €2.6/MWh worse in the back-test |
| Wind and solar forecast for D | residual load | Not used live: ENTSO-E publishes it after gate closure; estimated from the weather forecast instead (`src/res_proxy.py`) |
| Weather forecast issued on D-1 (Open-Meteo) | the wind/solar estimate | No estimate for D, as before the estimate existed (the residual-load features lose wind and solar); the run still publishes. Not yet tested end to end |
| Neighbours' prices (RO, GR, HU) | context only | Dashboard charts thin out; the forecast does not use them |
| TTF gas (daily download, cached) | the Trader Brief's context tile | Tile missing; fuel prices did not help the model and are not features |
| Outage snapshot, ENTSOG flows | research logs | Skipped and recorded in the manifest; never blocks the forecast |
| A physically impossible value (price outside −500…4000, negative load) | — | `QualityGateError`: those inputs never reach the model; the labelled naive backup is published |

## Clock changes (last Sunday of March and of October)

1. External jobs run in `Europe/Brussels` time (09:40, 10:10, watchdog 10:40). A job still in UTC must be switched before
   **28 March 2027**; in UTC the summer would leave the retry 50 minutes and the watchdog 20 minutes before gate closure.
2. GitHub's backup crons stay in UTC and start an hour later in summer; `tests/test_schedule.py` keeps both seasons inside
   the deadlines.
3. Look at the first two or three runs after the change: ENTSO-E's summer publication time for the load forecast has not
   been observed yet. A run that waited says `waiting` in `reports/run_manifest.json`.
4. Delivery days with 23 or 25 hours: Beat the Model skips them. Check the first forecast after each change by eye.

## Useful commands

* `python -m src.ops_issues daily` shows what the issue step would open or close (a dry run unless `--apply`).
* `python -m src.model_age` says whether a retrain is due (exit 0 when due).
* `python -m src.sync_state` brings the runner's data and models to your machine (needs `gh auth login`).
* `EMA_HOME=<folder>` and `EMA_NOW=<ISO time>` run the pipeline somewhere else, at a fixed clock, without touching
  `reports/`.
