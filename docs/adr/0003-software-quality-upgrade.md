# ADR-0003: Software quality upgrade (December 2026)

**Status:** Accepted
**Date:** 2026-12-05
**Deciders:** Aleks Aleksandrov (owner, single user)

## Context

The models are governed well (rules committed before each test, CV-only decisions, a live record), but the software around
them grew one experiment at a time. A review on 5 December 2026 found concrete defects, not just style issues:

* **Daylight-saving bug.** `predict_next_day` computed tomorrow as `midnight + 24 h`. On a clock-change day that lands an hour
  off (28 Mar 2027 → 29 Mar 01:00; 31 Oct 2027 → 31 Oct 23:00), no feature rows match and the run stops: no forecast.
* **Optional steps could block publishing.** Monte Carlo, the API export and the outage re-test ran before "Publish forecast"
  without `continue-on-error`; any failure there lost the day's live forecast. The publish step had no retry if `git push`
  was rejected because main moved during the run.
* **Two live records.** The API (`serving.track_record`) averaged all live days; the dashboard leaves out days whose forecast
  ran with missing prices. The web front end and the dashboard showed different live numbers.
* **Unverified pickles.** Model bundles restored from the Actions cache or the `pipeline-state` release were loaded with
  `joblib` (which can execute code) without any integrity check.
* **Silent failures.** 28 bare `except Exception` blocks; a failed optional step left only a warning line in a log.
* **No boundary between production and studies.** 60 flat modules; the daily path imported constants from two experiment
  scripts (`shadow` → `surge_training_experiment`, `gas_experiment`).
* **Local runs cannot reproduce the runner.** The local data copy differs from the runner's (4 Dec: a local re-run of the
  classifier study moved three untouched rows), so local results cannot be committed.
* **No linter, no type checker, no coverage measure; no end-to-end test of the daily run; no test pinned to a fixed back-test.**

Constraints (unchanged from ADR-0001/0002): free tools only; one maintainer; the daily forecast must never be put at risk;
Parquet files and `reports/` stay the source of truth; the private repository's identity is not published anywhere.

## Decision

Thirty-three items in four groups, implemented on branch `quality/adr-0003` and merged after CI passes. Where an item is
done differently from the first proposal, the reason is in the last column.

### A. Structure and tooling

| # | Item | Decision |
|---|---|---|
| 1 | Package split | One-off studies move to `src/experiments/`; a test forbids any import of them from production code or the app. Production modules stay in `src/`: saved model bundles pickle classes by module path (`src.models.LevelAdjusted`), so moving them would break every stored model. Weekly studies that the retrain runs (robust, weather, outage, battery study) stay in `src/` because production runs them. |
| 2 | ruff, mypy, named errors | `pyproject.toml`; ruff on the whole repository; mypy on the new and core modules first (list in `pyproject.toml`), widened over time. Optional steps go through one step runner that records the exception type and message instead of scattered `except Exception`. |
| 11 | Split the largest modules | Dashboard loaders move out of `app/theme.py`; Model Lab's tabs move to `app/model_lab/` (one module per tab). |
| 12 | Coverage threshold | `pytest-cov` in CI with a floor at the measured level (ratchet up, never down). |
| 27 | Typed settings | Frozen, validated dataclasses in `src/settings.py` (no new dashboard dependency; pydantic is not installed on Streamlit Cloud). `config.py` re-exports the old names. |
| 30 | uv, dev container | CI installs with `uv` (same lock file); `.devcontainer/` for a reproducible editor setup. The daily workflow keeps `pip` until `uv` has a record in CI. |
| 33 | Pre-commit hooks | ruff, a secret scan, and a guard that refuses `.env`, `interview_prep/` and `INTERVIEW_CONTEXT.md`. |

### B. Daily-run reliability

| # | Item | Decision |
|---|---|---|
| 3 | Named steps + run manifest | `src/steps.py`: each step records ok / skipped / failed, duration and error; `reports/run_manifest.json` (latest) and `reports/run_log.csv` (history). The morning brief and the warehouse read them. |
| 13 | Fallback forecasts | Ensemble → LightGBM → naive (same hour of the last published day), each labelled in `model_used`; the dashboard and brief say when a fallback ran. The live record scores whatever was published. |
| 14 | Time budget | Optional steps are skipped when the clock passes a cut-off before gate closure; the forecast is written before any optional step; post-forecast workflow steps no longer block publishing; publishing retries a rejected push after a rebase. |
| 15 | Dead man's switch | `watchdog.yml` (dispatched by the external scheduler, GitHub cron as backup) opens an issue if no live forecast for tomorrow exists by 10:30 CET; the daily run pings `HEALTHCHECK_URL` when that secret exists. Both need one setup step by the owner (docs/ops). |
| 16 | Restartable steps | A re-run on the same delivery day skips steps the manifest records as done for that day (`--resume`). Download and retrain were already restartable through the cache and `pipeline-state`. |
| 17 | Reliability target | Target: live forecast published before 11:30 CET on 98 % of days (rolling 30 days); `src/slo.py`, shown in Model Lab, an issue when it is missed. |
| 20 | Clock and DST | `src/clock.py` (one injectable "now"); the delivery-day bug fixed with calendar arithmetic; tests for the 23- and 25-hour days, the gate-closure cut-off and quarter-hour products. |

### C. Data and model correctness

| # | Item | Decision |
|---|---|---|
| 5 | Model registry | `src/registry.py`: bundles carry metadata (schema version, trained-until, features, code hash, library versions); loading checks it and runs declared upgrades. The one-off spike-model refit becomes upgrade 1 → 2. |
| 6 | Data contracts | `src/contracts.py`: required columns for every report the dashboard, API or brief reads; checked by the pipeline before publishing and by the dashboard when it loads a file. |
| 18 | As-of store | `src/asof.py`: values with the time they were first known, queried "as of" any moment. Filled from now on (publication times of past data are unknown). |
| 19 | Train/live consistency | The daily run saves the features it used; the next run rebuilds them through the back-test path and logs every difference (`reports/feature_skew.csv`), separating revised inputs from real skew. |
| 21 | Source quality gates | Declarative freshness / completeness / range checks per input source (`src/quality.py`); results go to the manifest and `reports/source_quality.csv`. |
| 22 + 32 | Integrity, SBOM | SHA-256 of every model and `pipeline-state` asset is committed to git (`reports/state_checksums.json`) and verified before loading; a mismatch refuses the file. A CycloneDX SBOM is built in CI. Sigstore attestations are not used: GitHub supports them for private repositories only on Enterprise Cloud, and keyless signing would write the private repository's identity to a public transparency log. |
| 23 | Golden back-test | A frozen feature fixture (`tests/fixtures/golden_features.parquet`); a fixed train/test split must reproduce the recorded MAE within tolerance. |
| 24 | Reproducible training | A test trains twice on the same data and requires identical predictions. |
| 25 | Randomised leakage tests | `hypothesis` perturbs any data published after gate closure and requires every feature of the delivery day to stay the same. |
| 4 | End-to-end test | The daily path (features → models → forecast → live log → manifest) runs on synthetic data in CI. |
| 28 | Shared read models | `src/readmodels.py` computes the live record once; the dashboard, the API, the brief and the warehouse check use it, so they cannot disagree. |

### D. Experiments, dashboard checks, repository

| # | Item | Decision |
|---|---|---|
| 9 | Experiment harness | `src/experiments/harness.py`: candidates + rule → walk-forward, DM test, decision, with the registration file's SHA-256 and first commit in the output; `--audit` checks for every past decision that its registration was committed before its result. |
| 26 | Walk-forward cache | `evaluate.walk_forward(..., cache=True)` keys predictions by data hash, model description, months and code hash. |
| 10 | Translations | English stays the key (the gettext convention); instead of rewriting 1,849 entries, CI renders every page in Bulgarian and fails on any text that fell back to English. Same goal (no silent fallback), no mass edit. |
| 29 | Visual and accessibility checks | A CI job opens every page in light/dark × EN/BG with Playwright, fails on a Streamlit exception or a new axe violation, and uploads the screenshots. No pixel baselines: the data changes every day, so a pixel diff would fail daily. |
| 31 | Workflow hardening | Every action pinned to a commit SHA (Dependabot keeps them current); permissions per job, read-only by default. |
| 7 | Generated data in git | Reports no reader uses stop being committed. Moving all of `reports/` out of git is deferred: the hosted dashboard reads the repository, and reading release assets from a private repository needs a token in Streamlit's secrets. Revisit when `.git` passes 500 MB. |
| 8 | Sync | `python -m src.sync_state` downloads the runner's data, models and warehouse from `pipeline-state` (verified by checksum), so local runs match the runner. |

## Options considered (the contested ones)

* **Package split depth.** *Full split* (`core/`, `pipeline/`, `experiments/`) – clearest, but breaks every pickled bundle and
  every `python -m` path at once. *Experiments only* (chosen) – the boundary that matters (production must not depend on
  studies) with no risk to stored models.
* **Translations.** *Keys* (`t("forecast.title")`) – robust to English edits, but a mass rewrite of every page. *English as key
  + CI coverage* (chosen) – what gettext does; drift is caught in CI instead of at runtime.
* **Release integrity.** *Sigstore / artifact attestations* – unavailable or privacy-leaking for a private repository.
  *HMAC with a secret* – needs a key on every machine that loads a model. *Checksums committed to git* (chosen) – tampering
  with a release asset then needs a visible commit to main.
* **Generated data.** *All reports to release assets* – cleaner history, but needs a token on Streamlit Cloud. *Trim and
  measure* (chosen for now) – no new secret, no change to how the dashboard reads data.

## Consequences

* Easier: seeing what the daily run did (manifest), trusting what it loaded (checksums, registry), changing code without
  silently changing results (golden, determinism, end-to-end, leakage tests), running locally on the runner's state (sync).
* Harder: every new report needs a contract entry; every new production dependency on a study is refused by a test.
* Owner steps: add the watchdog to the external scheduler, optionally create a healthchecks.io check and its secret, and run
  `pre-commit install` once (docs/ops/quality.md).
* Revisit: moving `reports/` out of git (trigger above); widening mypy to every production module.

## Action items

1. [x] Fix the DST delivery-day bug; clock module and DST tests (#20)
2. [x] Tooling: ruff, mypy, coverage, pre-commit, uv, dev container (#2, #12, #30, #33)
3. [x] Workflow hardening and SBOM (#31, #32)
4. [x] Experiments split with import boundary (#1)
5. [x] Step runner, manifest, time budget, resume, publish ordering, push retry (#3, #14, #16)
6. [x] Fallback forecasts, watchdog, reliability target (#13, #15, #17)
7. [x] Model registry and state checksums; sync (#5, #22, #8)
8. [x] As-of store, quality gates, skew check, contracts (#18, #21, #19, #6)
9. [x] End-to-end, golden, determinism and leakage tests (#4, #23, #24, #25)
10. [x] Experiment harness, walk-forward cache, typed settings (#9, #26, #27)
11. [x] Read models, dashboard splits, translation coverage, visual CI (#28, #11, #10, #29)
12. [x] Generated files in git: measured, no trim yet (#7, see below)

### Implementation notes (5 Dec 2026)

* All twelve items are on branch `quality/adr-0003`; 292 tests pass, mypy passes on the typed modules, ruff is clean.
* #7, measured instead of trimmed: `.git` 70 MB (32 MB packed), `reports/` 25 MB in 134 tracked files. Most growth comes
  from the weekly rewrite of `reports/predictions.csv` (9 MB) and `market_hourly.parquet` (4 MB). Tracked reports that no
  production code reads total about 0.5 MB and are the registered studies' evidence, so they stay. The trigger to move
  generated data out of git stays at `.git` > 500 MB.
* The end-to-end test found a real defect while this was built: at the last chance the data step could be skipped by the
  time budget, which forced the naive backup on a day with good data. Data steps are now never skippable.
* First run after merge: model files written before the registry have no recorded hash, so they are trusted on first use
  once and recorded; from then on a file whose hash is not in `reports/state_checksums.json` is refused.
