# Operating the daily run after ADR-0003

What changed for the person who runs this project, and the few steps only the owner can take. Decisions and reasons:
[ADR-0003](../adr/0003-software-quality-upgrade.md).

## Owner steps (once)

1. **Watchdog in the external scheduler.** In cron-job.org (the same account that triggers the forecast,
   [external-trigger.md](external-trigger.md)), add a job that calls the `workflow_dispatch` API of `watchdog.yml` at
   **10:40 Brussels time** (job time zone `Europe/Brussels`) every day, with the same token setup as the forecast trigger.
   The workflow's own cron (09:45 UTC: 10:45 CET, 11:45 CEST) is the backup. If tomorrow has no complete live forecast by
   then, it opens an issue "No live forecast for YYYY-MM-DD yet", and it closes that issue once the forecast exists. It checks
   only from 10:30 to 12:00 Brussels time, so a backup run that GitHub starts hours late stays quiet (on 7 Dec 2026 one ran
   just after midnight and opened a false alarm). 10:40 comes after both forecast triggers (09:40 and 10:10) and 80 minutes
   before the 12:00 gate closure, all year. A job created earlier at 09:40 UTC: switch it to Brussels time before 28 March
   2027 (in UTC, summer would leave it 20 minutes).
2. **Dead man's switch (recommended since the outage of 21 Dec 2026).** Create a check at a monitoring service such as healthchecks.io (period 1 day, grace about
   2 hours). Store its ping URL as the repository secret `HEALTHCHECK_URL`. The daily run pings it on success and calls
   `<url>/fail` on failure. Without the secret the step does nothing. This catches the case where GitHub
   runs nothing at all, as from 21 Dec 2026, when a spending limit stopped every job, the watchdog included.
3. **Pre-commit hooks.** Run `pre-commit install` once in your checkout (the dev container does it for you). Every commit
   then runs ruff and a guard that refuses `.env`, `interview_prep/`, Streamlit secrets, keys and any value from your local
   `.env`.
4. **After merging this branch:** reboot the Streamlit app (it reads the new `app/data.py` and `app/model_lab/`).

## Actions minutes

The repository is private, so CI and the live forecast share one monthly allowance of Actions minutes, and when it is used up
GitHub starts neither. From 2 to 21 Dec 2026 the jobs billed about 2,500 minutes: CI 1,580, the forecast 800, the rest 140.
Since then a change runs only the CI jobs its files can break (`src/ci_scope.py`); the weekly run is complete. To run
everything on a branch: `gh workflow run ci.yml --ref <branch>`.

## What the daily run writes now

| File | What it is |
|---|---|
| `reports/run_manifest.json` | the latest run: every step (ok / skipped / failed, seconds, error type), facts (model used, gate time, backup day) |
| `reports/run_log.csv` | one row per step for every run |
| `reports/state_checksums.json` | SHA-256 of every model file the pipeline wrote; a pickle is loaded only if its hash is listed |
| `reports/slo.json` | reliability target: live forecast complete by 11:30 Brussels on D-1, 98 % of the last 30 days |
| `reports/source_quality.csv` | per-source range, stuck and coverage checks on the window the forecast uses |
| `reports/feature_skew.csv` | features whose live values look unlike training (missing, or outside the 0.5-99.5 % range) |

`python -m src.steps` prints the latest manifest as a table. The job summary on GitHub shows the same table, and the
failure issue quotes it.

## When something goes wrong

See the runbook: [runbook.md](runbook.md) (situations, what each input's absence does, the clock-change checklist).

## Working locally

* `python -m src.sync_state` downloads the runner's raw data and models (needs `gh auth login`) and verifies the models.
  `--parts warehouse` adds the DuckDB file.
* `EMA_HOME=<folder>` moves data, reports and models elsewhere, as in a test or a what-if run. `EMA_NOW=<ISO time>` fixes
  the clock. Local runs in the real checkout do not write the run manifest or run log: those are the workflow's record.
* `python -m src.experiments.harness --audit` checks the pre-registration record. Register a new study before running it:
  `python -m src.experiments.harness --register NAME --doc docs/experiments/x.md --study src/experiments/x.py --results ...`.
* Studies can use `src.wfcache.cached_walk_forward` to skip refits when nothing changed (`EMA_WF_CACHE=0` turns it off).

## Updating Python dependencies

`requirements-lock.txt` is built by a resolver (uv), so every pin in it installs together on Linux, Windows and macOS.
Dependabot does not touch it: it changed one pin at a time and three grouped PRs in a row could not be installed.

* `scripts/update_lock.sh -P <package>` upgrades one package, plus whatever it needs. Use it for a security fix.
* `scripts/update_lock.sh --upgrade` takes the newest versions that install together. Review the diff for major versions
  (for example `entsoe-py`, which the daily download depends on) and upgrade those one at a time instead if any appear.
* `scripts/update_lock.sh` with no option keeps every pin and only adds or drops what a change to `requirements.txt` or
  `app/requirements.txt` needs.

Then run the tests and open a pull request. CI's `pipeline-deps` job installs the pipeline from the new lock on Linux and
imports every module; `security` audits each pin. CI also runs weekly, so a newly published vulnerability in a pin fails
that run (GitHub emails the owner). The web app and the Actions pins still get weekly Dependabot pull requests.

A vulnerability with no fixed release yet can be accepted in `scripts/audit_deps.py`: one alert, a reason, and a last day after
which CI fails again by itself. Use it only when the project cannot reach the vulnerable code.

The web app is audited by npm in CI's `web` job: a high or critical alert in what the site ships fails it, one in the build and
lint tools only warns. To fix alerts, run `npm audit fix --package-lock-only --before=<a week ago>` in `web/`: a release that is
only hours old is where a tampered package would still be undiscovered. Compare the lock file afterwards: npm on Windows can drop
the `@emnapi` entries under `@tailwindcss/oxide-wasm32-wasi`; put them back.

## Size of the repository (ADR-0003 #7)

Measured on 5 Dec 2026: `.git` 70 MB (32 MB packed), `reports/` 25 MB in 134 files. The weekly rewrite of
`reports/predictions.csv` (9 MB) and `market_hourly.parquet` (4 MB) is most of the growth. Tracked report files that no
production code reads total about 0.5 MB; they are the registered studies' evidence, so they stay. Revisit moving generated
data out of git when `.git` passes 500 MB (`git count-objects -vH`). That move needs a Streamlit token for the private repo.
