# External trigger for the daily forecast (cron-job.org)

Why: GitHub starts scheduled workflows late, sometimes by 8-12 hours (late November 2026), after the 12:00 CET gate closure.
A `workflow_dispatch` call starts the run within seconds. See ADR-0001. GitHub's own schedules stay as a backup, and the
guard job stops every run after the first one that published tomorrow's live forecast, so extra triggers are harmless.

## 1. Create a token that can only start this workflow (GitHub)

1. GitHub -> Settings -> Developer settings -> Personal access tokens -> **Fine-grained tokens** -> Generate new token.
2. Name: `daily-forecast-trigger`. Expiration: at most 1 year (put a reminder in your calendar to rotate it).
3. Repository access: **Only select repositories** -> `energy-market-analytics`.
4. Permissions -> Repository permissions -> **Actions: Read and write**. Leave everything else at "No access".
5. Generate, and copy the token once. Never commit it or paste it into a chat.

## 2. Create the jobs (cron-job.org, free account)

Create **two** jobs with the same request, at **09:40** and **10:10 Brussels time**: set each job's time zone to
`Europe/Brussels`, so the clock change in March and October moves nothing. A normal run takes 8 to 11 minutes; the second
job is a retry with about 1 h 50 min to spare before the 12:00 gate closure. These times are declared in `src/settings.py`
(`Schedule`), and `tests/test_schedule.py` checks them, and GitHub's backup crons, against the last chance, the reliability
deadline (11:30) and gate closure, in winter and in summer.

Why not earlier: ENTSO-E publishes Bulgaria's load forecast for tomorrow in the morning (missing in every fetch up to 05:52 UTC,
present from 08:50 UTC in winter; docs/experiments/2026-12-live-res-forecast.md), and the model is about EUR 2.56/MWh worse
without it. A run before the last chance (09:30 Brussels time) that finds it missing publishes nothing and leaves the day to a
later run; from the last chance on, a run publishes whatever it has. An earlier trigger is therefore harmless but useless.
The watchdog job (docs/ops/quality.md) runs at 10:40 Brussels time, after both.

| Field | Value |
|---|---|
| URL | `https://api.github.com/repos/aleks-al-aleksandrov/energy-market-analytics/actions/workflows/next_day_forecast.yml/dispatches` |
| Method | `POST` |
| Header | `Authorization: Bearer <the token>` |
| Header | `Accept: application/vnd.github+json` |
| Header | `X-GitHub-Api-Version: 2022-11-28` |
| Body | `{"ref":"main"}` |
| Time zone | Europe/Brussels |
| Notify on failure | on |

GitHub answers `204 No Content` when the run was created. Check under Actions that a `workflow_dispatch` run appeared.

## Clock changes (last Sunday of March and of October)

* **Jobs created in UTC before December 2026** (08:40 and 09:10 UTC, watchdog 09:40 UTC): switch each job's time zone to
  `Europe/Brussels` and set 09:40, 10:10 and 10:40 **before 28 March 2027**. In UTC, summer would leave the retry 50 minutes
  and the watchdog 20 minutes before gate closure.
* GitHub's backup crons stay in UTC. In summer they start an hour later in Brussels: the forecast backups at 10:53 and
  11:13 CEST, the watchdog backup at 11:45 CEST. `tests/test_schedule.py` keeps both seasons within the deadlines.
* After each change, look at the first two or three runs. ENTSO-E's summer publication time for the load forecast has not
  been observed yet (live runs began in November 2026). A run that waited for it says `waiting` in
  `reports/run_manifest.json`; a published run that had none shows `load_forecast` with `live_missing` 1.0 in
  `reports/feature_skew.csv`.

## 3. Manual runs

* Normal: `gh workflow run next_day_forecast.yml --ref main` (stops at the guard if tomorrow's live forecast exists).
* Force a new forecast, at once even without the load forecast: add `-f force=true`. Retrain first: add `-f retrain=true`.

## Fallback without a third party

Windows Task Scheduler on a computer that is on in the morning, action:
`gh workflow run next_day_forecast.yml --repo aleks-al-aleksandrov/energy-market-analytics --ref main`.

## Revoking

Delete the token on GitHub; the cron-job.org calls then fail with 401 and nothing else changes.
