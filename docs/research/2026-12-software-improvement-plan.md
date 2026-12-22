# Improvement plan: towards better software (9 December 2026)

A ranked backlog for the whole project: the daily run, data, forecasts, evaluation, dashboard, code, docs, security and
product. It builds on `docs/research/2026-12-improvement-research.md` (forecast ideas) and ADR-0001 to ADR-0004. Nothing here
is adopted yet. Every model change still goes through ADR-0004: a rule written in advance, decided on the CV months or on
shadow days.

**How to read it.** Section 1 is where the project stands, with numbers. Section 2 is what "better" means, as targets.
Section 3 lists every item (J, the Streamlit UI and UX, was added on 9 December from a page-by-page review) with effort (S = under a day, M = a few days, L = a week or more) and value. Section 4 orders
them into three phases. Section 5 is what not to do. Section 6 asks the questions only the owner can answer.

Every fact below was checked on 9 December 2026 against the repository, the reports and the last daily run
(`gh-48263099056-1`).

---

## 1. Where the project stands

### Strong already (keep)
- **Honest decisions.** Rules are written before results (`docs/experiments/`; `python -m src.experiments.harness --audit`:
  10 studies, 0 errors). Holdout and live results are reported, not used to tune. Since ADR-0004 the band is scored on
  calibration and width together, and new ideas can be tested prospectively as shadows.
- **A careful daily run.** An external trigger, with GitHub's own schedules kept only as a backup; a guard so only one run
  publishes; a run manifest and a step log; a reliability target; a backup chain (adaptive ensemble → LightGBM alone →
  naive, `src/fallback.py`); checksummed models (`src/registry.py`); a durable copy of data and models outside the Actions
  cache (the `pipeline-state` release).
- **Guards against look-ahead and silent breakage.** An as-of record of input vintages since 5 Dec 2026 (`src/asof.py`), a
  train/live skew check (`src/skew.py`), contracts on the published files (`src/contracts.py`).
- **Serious CI.** ruff, mypy, 335 tests with a coverage floor, a smoke test of every page (English/dark and Bulgarian/light),
  a test that every page is fully translated, Playwright screenshots of every page with an axe accessibility scan, a build of
  the web front end with its own i18n check, pip-audit, gitleaks, a CycloneDX SBOM, Dependabot, pre-commit hooks and a dev
  container.
- **A polished, bilingual dashboard** (13 pages, English and Bulgarian, dark and light) and a Next.js front end on static JSON.

### What the live record says (7 Nov – 9 Dec 2026, about 27 scored days)
| Measure | Live | Back-test | Note |
|---|---|---|---|
| Error vs naive (skill) | 18.5 % better (95 % interval −4 % to +40 %) | 26 % | the live interval still includes zero |
| Band coverage (target 80 %) | 65 % | 68 % on the holdout | prices fall below the band in 23 % of hours, above it in 14 % |
| Band score vs a naive band | about €314 vs €399 | — | computed on a scratch copy; the first official figures come with the next daily run |
| Battery revenue, share of perfect | 56.5 % (€50.8k per MW-year) | 89 % (€102k) | `reports/live_battery.csv`: 27 days, beat naive on 14 |
| On time (complete by 11:30 Brussels on D−1) | 25 of 30 days (83 %) | target 98 % | missed 28, 29 and 30 Nov, 2 and 4 Dec (`reports/slo.json`) |

Open issues: the live alarm says "re-test" (coverage 65 %, below its 71 % line); the reliability target is missed; and
"No live forecast for 2026-12-09" is a **false alarm**. The watchdog has an external trigger at 09:40 UTC, but its backup
GitHub schedule (09:45 UTC) started 13.5 hours late, just after midnight Brussels time, and checked a delivery day whose
forecast was not yet due. Nothing closes such an issue.

### Software in numbers
| | |
|---|---|
| Production modules | 61 in `src/` (+ 20 one-off studies in `src/experiments/`) |
| Dashboard | 13 pages, 9 app modules, 6 Model Lab tab modules; `app/theme.py` 785 lines, `app/i18n_bg.py` 1,939 lines |
| Tests | 59 files, 335 tests, 5 min 40 s locally, of which six end-to-end tests take about 3.5 min; 35 warnings |
| Type checking | mypy on 16 files; the core forecasting modules (`predict_next_day`, `ensemble`, `features`, `ingest`) are not among them |
| Broad `except Exception` blocks | 23 |
| README | 934 lines, about 225 of them the December change log |
| Repository | `.git` 84 MB; `reports/` 26 MB in 142 files; a bot commit every day |
| Model Lab | draws 21 Plotly charts on every load: all 6 tabs, though only one is visible |
| Daily run | about 7.5 min on 9 Dec; the ingest step took 385, 189 and 137 s in the last three runs |

### Risks outside our control
- **ENTSO-E is moving its Transparency Platform to a new system and website** (its site says so; no date is fixed). Data
  users have reported gaps around the change. The daily run takes every price, load and renewables input from ENTSO-E.
- **Streamlit Community Cloud puts an app to sleep after about 12 hours without visits** (Streamlit staff on the forum,
  November 2026), and a push does not reliably wake it. The first visitor of the morning can meet a wake-up screen and a
  slow start.
- **GitHub's schedules are unreliable.** The forecast and the watchdog have external triggers. The Monday retrain runs only
  on GitHub's schedule (03:00 UTC); on 7 Dec it started at 12:58 UTC, after that day's forecast had been published.
- **Summer time from Sunday 28 March 2027.** The external jobs run in UTC. In summer gate closure is 10:00 UTC, so the
  09:10 UTC retry keeps 50 minutes and the 09:40 UTC watchdog 20. `docs/ops/quality.md` says to "move it earlier when the
  clocks change": a manual step that is easy to forget.

---

## 2. What "better software" means here

Principles:
1. **Correct before clever.** No look-ahead, the same code path live and in the back-test, the same number on every page.
2. **The forecast is published every day before gate closure**, and every alarm is real.
3. **Decisions by rules fixed in advance** (ADR-0002, ADR-0004).
4. **Live first.** The first thing a user sees is the live record, with the back-test next to it.
5. **Fast and clear.** A page answers its question at a glance, in either language, on a phone too.
6. **Simple for one maintainer, on free tools.**

Targets:

| Measure | Now | Aim |
|---|---|---|
| On time, last 30 days | 83 % | 98 % or more |
| False alarms open | 1 | 0, and ops issues close themselves |
| Band coverage, live | 65 % | 75–85 %, with a band score below the naive band's |
| Model Lab | 21 charts per load | only the open tab drawn |
| Local test run | 5 min 40 s | under 2 min by default; the full suite in CI |
| mypy | 16 files | the whole daily path |
| Coverage floor | 45 % | 60 %, in steps |
| Broad `except Exception` | 23 | none outside the step runner |
| Test warnings | 35 | none from the project's own code |
| README | 934 lines | about 300 |

The live skill is not a target: it is measured, and model changes go through ADR-0004.

---

## 3. The backlog

### A. Daily run and operations

| # | Item | Effort | Value |
|---|---|---|---|
| A1 | **A watchdog that cannot cry wolf.** Check only inside its window (about 10:15–12:00 Brussels on D−1) and exit quietly outside it, so a late backup run cannot raise an alarm. Close a "No live forecast for D" issue with a comment once D's live forecast exists (this also closes the false alarm open now). | S | High |
| A2 | **Ops issues that clear themselves.** The daily run comments on the reliability-target and live-alarm issues and closes them when their condition clears (30-day share back at 98 %; alarm out of "re-test"). | S | Medium |
| A3 | **A schedule that survives the clock change (before 28 Mar 2027).** Set the cron-job.org jobs to the Europe/Brussels time zone: forecast at 09:40 and 10:10, watchdog at 10:40, all year. Check first when ENTSO-E publishes the load forecast in summer. Make the watchdog window local (A1), and add a test that the triggers, the last-chance time and the deadline keep their order and margins in winter and in summer. | S | High |
| A4 | **ENTSO-E resilience.** (a) A weekly canary (CI already runs weekly) that calls every ENTSO-E query the run uses and checks shape and freshness, so an API change shows up before a forecast depends on it. (b) Write down, per input, what the run publishes without it (the backup chain exists; the per-input behaviour is not documented). (c) Look for a second source of the Bulgarian day-ahead price. No free official IBEX API was found, so ask IBEX, or check whether Nord Pool's data services cover Bulgaria. | M | High |
| A5 | **An external dead man's switch (owner step).** The run pings `HEALTHCHECK_URL` when that secret exists. It does not exist yet: the step was skipped on 9 Dec. A healthchecks.io check (period 1 day, grace 2 h) is the only alarm that fires when GitHub runs nothing at all. | S | Medium |
| A6 | **The Monday retrain off GitHub's schedule.** Give it an external trigger too, or let the first daily run retrain when the models are more than 7 days old, so the week's first forecast does not depend on when GitHub starts the job. | S | Medium |
| A7 | **Stop the weekly retrain from re-committing the whole back-test.** Measured on 10 Dec (`docs/research/2026-12-a7-repository-growth.md`): the daily logs add about 20 KB a day; the Monday retrain adds about 4 MB a week, mostly `reports/predictions.csv` at full float precision. Proposed: round it on write (A7a), a fixed commit list for the scheduled retrain (A7b), a back-test drift line in the run log (A7c). Done on 10 Dec with the owner's go-ahead (branch `feat/a7-growth`). | S | Medium |
| A8 | **A time budget per step** in the manifest, with a warning when a step takes three times its median (the ingest varied from 137 to 385 s in the last three runs): an early sign of a degrading source. | S | Low |
| A9 | **Keep CI from starving the live forecast** (added 22 Dec, after GitHub stopped every job on 21 Dec for billing and the forecast for 23 Dec was missed). Done: CI runs only the jobs a change can break (`src/ci_scope.py`), the end-to-end tests are faster, and a late Monday schedule no longer retrains twice (`src/schedule_guard.py`). Owner: the payment or budget, and the dead man's switch (`docs/ops/quality.md`), the only alert that does not itself depend on GitHub. Found but left alone: the live run refits 86 wind and solar models every day (`src/res_proxy.py`, about 48 s); a cache would save that time but adds a way for the published forecast to be wrong. | S | High |

### B. Data quality and live/back-test parity

| # | Item | Effort | Value |
|---|---|---|---|
| B1 | **The as-of record for every input.** `src/asof.py` (since 5 Dec 2026) tracks the prices of the 7 days before delivery and the delivery day's TSO forecasts. Extend it to the weather-forecast run, gas, regional prices and capacities, so any live day can be replayed exactly. The €3.42/MWh over-optimism found in the back-test (a wind/solar forecast assumed available before gate closure) is the kind of error this prevents. | M | High |
| B2 | **A parity gate.** Each day, rebuild yesterday's live features through the back-test path from the as-of record and compare them hour by hour; a difference beyond tolerance fails the step. `src/skew.py` flags live values that are missing or outside the training range, but it cannot see an in-range value built differently. | M | High |
| B3 | **Contracts for the raw inputs.** `src/contracts.py` checks the published files. Extend it, or adopt pandera (the common DataFrame-contract library), to every source: ranges, freshness, no duplicate timestamps, 23/24/25-hour days. `reports/source_quality.csv` already covers part of this. | M | Medium |
| B4 | **Input vintages next to the forecast.** Record when each input was published (load forecast, weather run, prices) in the forecast's metadata, so a bad day can be explained from its own files. | S | Medium |

### C. Forecast quality (each through an ADR-0004 registration)

| # | Item | Effort | Value |
|---|---|---|---|
| C1 | **Pooled BG + RO + HU training as a shadow.** On CV it was €0.26 better (p 0.24 after Holm) and slightly worse on surge hours, so it failed the rule. It is not significantly worse, so ADR-0004 allows a shadow. Reported only: it did best on the December surge days and worse in calm November. | M | Medium–High |
| C2 | **Quantile Regression Averaging for the band** (Nowotarski & Weron): quantile regression on the four members' point forecasts, the standard interval method in price forecasting, judged on the interval score against today's band. It can be scored from `member_log.csv` without extra daily compute. | M | Medium–High |
| C3 | **A band by hour and side.** Separate adaptive offsets per hour block and per side (live, 27 % of night hours fall below the band). Scored from `band_log.csv`; this is ADR-0004 action item 4. | S | Medium |
| C4 | **Online combination of the members** (Bernstein online aggregation, CRPS learning; Berrisch & Ziel) instead of weights proportional to 1/MAE² over 14 days. The reference code is the R package `profoc`; a Python version is short. | S–M | Medium |
| C5 | **Regional evening-ramp features**, inside C1's pooled model rather than alone (earlier regional inputs hurt in the surge). | S–M | Medium |
| C6 | **A foundation-model member** (Chronos-2 or TabPFN-TS with covariates) as a shadow. Cheap to try; the published evidence is mixed. | S–M | Uncertain |
| C7 | **A Model Confidence Set on the leaderboard** (Hansen, Lunde & Nason): show which models cannot be told apart from the best, not only pairwise tests against the naive. | S | Medium |

### D. Evaluation and monitoring

| # | Item | Effort | Value |
|---|---|---|---|
| D1 | **A watch rule on the band score**, written before it is computed on live days (for example: band score worse than the naive band's over 30 days → watch). The live alarm checks skill and coverage; nothing watches the band score yet. | S | Medium |
| D2 | **The live record by day type**: calm, rising and surge days, by the day-on-day change in price. The forecast stays too high on calm or falling days and too low in surges, and one average hides both. | S | Medium |
| D3 | **A weekly digest** as an issue comment: live record, shadows, band score, reliability, open issues. | S | Medium |
| D4 | **Freeze study code at its result.** The audit notes 5 studies whose code changed after their first result (all in one commit on 5 Dec). Record each result's commit and re-run a study from it. | S | Low–Medium |

### E. Dashboard: speed, clarity and honesty

| # | Item | Effort | Value |
|---|---|---|---|
| E1 | **Draw only the open tab in Model Lab.** Streamlit 1.66 supports lazy tabs: `st.tabs([...], on_change="rerun")`, then `if tab.open:` around each tab's content. That means one tab's charts instead of 21. `bind="query-params"` can also put the open tab in the URL. Do the same on any other page with tabs. | S | High |
| E2 | **A speed budget in CI.** The Playwright job already loads every page; record the time to the first chart per page and fail above a budget. | S–M | Medium |
| E3 | **Cheaper reruns.** `st.cache_data(refresh_mode="background")` for the report loaders (the files change once a day), `st.fragment(parallel=True)` for independent sections, `st.skeleton` while charts load. All three are in the installed 1.66.1. | S | Medium |
| E4 | **Live first on Home.** The Home headline shows back-test figures ("26 % smaller error than the naive baseline"; €102k per MW-year, 89 % of perfect) while the live figures are 18.5 % and 56.5 %. Lead with the live figure and its interval, with the back-test next to it, as the Trader Brief already does. | S | High |
| E5 | **A fan chart.** Show the 50 % and 80 % bands together. In a 2026 Bank of England working paper, fan charts conveyed both the forecast and its uncertainty best among the formats tested. It needs calibrated 25/75 % quantiles, so it waits for a band candidate (C2/C3) that passes. | M | Medium |
| E6 | **The Trader Brief on a phone.** On a 375 px screen the title, intro and three metadata chips (one per line) fill the first screen, and the KPI tiles only start at its bottom edge. The two-column grid leaves an empty cell after the fifth tile. Shorten the intro on narrow screens, put the chips on one line, and fill the grid. The live status uses an emoji (❌ Re-test); use the theme's status badge with text instead. | S | Low–Medium |
| E7 | **Navigation by question.** There are 13 pages plus 6 Model Lab tabs. Group them as *Tomorrow* (Brief, Forecast, Battery), *The market* (Overview, Drivers, Cross-border, Grid, Weather) and *Can I trust it?* (live record, Model Lab, How to read, About), once the owner's daily use is known (section 6). | S–M | Medium |
| E8 | **The morning start.** The hosted app sleeps after about 12 hours without visits. Options: accept it; make the static front end (`web/`) the morning view and Streamlit the deep dive; or host the dashboard somewhere it does not sleep. | S–M | Medium |
| E9 | **The same numbers and words in both front ends.** The API export already uses the dashboard's read model for the live record. Extend this to every shared figure, and use the same terms and colours for model, naive and band. | S | Low–Medium |
| E10 | **Charts as data.** A "show as table" option on the key charts, for screen readers and for copying numbers. | S | Low |
| E11 | **Every time with its zone.** The Brief shows "Generated 2026-12-09 10:50" (Sofia time, `LOCAL_TZ`) next to "Gate closure 12:00 CET on D-1", so it reads as 70 minutes before gate closure when the forecast was made at 09:50 CET. Label every time with its zone, or use the market's zone throughout. | S | Low–Medium |

### F. Code and tests

| # | Item | Effort | Value |
|---|---|---|---|
| F1 | **Type-check the forecasting path.** Add `predict_next_day`, `track_record`, `shadow`, `calibrate`, `ingest`, `features`, `ensemble` and `serving` to mypy; none is checked today. | M | Medium |
| F2 | **Raise the coverage floor in steps** from 45 %, never down; test the daily path first. | S per step | Medium |
| F3 | **The last 23 broad `except Exception` blocks.** Name the error, or run the step through `src/steps.py` so a failure is recorded, not swallowed. | S–M | Medium |
| F4 | **Split the largest modules**: `app/theme.py` (785 lines), `app/views/6_Battery.py` (466), `src/ingest.py` (463), `app/views/3_Forecast.py` (418), `src/ml_plus.py` (409). | M | Medium |
| F5 | **Translations both ways.** A test already fails on untranslated text. Add the reverse check (Bulgarian entries whose English text no longer appears anywhere) and remove the orphans; consider message IDs only for long paragraphs. | S | Low–Medium |
| F6 | **One Python, one installer.** CI installs with uv on 3.12, the daily run with pip on 3.12, and the local environment runs 3.13.1. ADR-0003 kept pip in the daily run until uv had a record in CI, and it has one now. Pin one version everywhere. | S | Medium |
| F7 | **Faster tests.** Six end-to-end tests take about 3.5 of the 5 min 40 s. Mark them `slow`, run them in CI and before a merge, and add `pytest-xdist` for the rest. | S | Medium |
| F8 | **Property-based tests** (Hypothesis) for the clock and DST functions, gate closure, the interval score, the adaptive band step and Holm: the places where one edge case costs a day's forecast. | S | Medium |
| F9 | **No pickles for models.** Models are joblib files whose SHA-256 is checked before loading. LightGBM's text format and plain arrays for the linear models would remove code execution on load altogether. | M | Medium |
| F10 | **Zero warnings from the project's code.** The 35 warnings include a Diebold-Mariano test dividing by a zero variance (`src/evaluate.py:110`), `DataFrame.round` on frames with timestamps (`src/ensemble.py:146`, `src/live_scores.py:42`, harmless but noisy) and a mean of an empty slice (`src/quarter_hour.py`). Fix them, then make the project's own warnings errors in tests. | S | Low–Medium |

### G. Documentation

| # | Item | Effort | Value |
|---|---|---|---|
| G1 | **A short README.** Move the dated "What changed" sections (about 225 lines) to `CHANGELOG.md`; keep the purpose, live results first, the quick start, a diagram and links. | S | Medium |
| G2 | **One architecture diagram**: sources → ingest → features → members → ensemble → band → publish → dashboards and API, showing where each check sits. | S | Medium |
| G3 | **One runbook** ("when X happens, do Y"). Merge `docs/ops/quality.md` and `docs/ops/external-trigger.md`, and add the clock-change checklist (A3) and the ENTSO-E outage case (A4). | S | Medium |
| G4 | **The model card with live numbers** (skill, band score, battery capture) and the date of the last update. | S | Low–Medium |

### H. Product: more useful to a trader

| # | Item | Effort | Value |
|---|---|---|---|
| H1 | **Alerts on conditions**, not only the daily brief: spike risk high, tomorrow's band crossing a price the user sets, the backup forecast published. Telegram is already wired. | S–M | Medium |
| H2 | **A documented data feed**: tomorrow's forecast and band as CSV/JSON. The static JSON exists; document and version its schema. | S | Medium |
| H3 | **The live battery result next to the back-test** (56.5 % vs 89 % of perfect), with what was lost on which days. | S | Medium |
| H4 | **Quarter-hour forecasts.** The market trades 15-minute products; the forecast is hourly. First measure live how much the within-hour shape adds (`live_detail.csv` scores it). A 15-minute model is a large step. | L | Uncertain |

### I. Security and privacy

| # | Item | Effort | Value |
|---|---|---|---|
| I1 | **Built-in sign-in if the app is shared more widely.** The app relies on Streamlit Cloud's viewer list; its own password screen (`app/auth.py`, 233 lines) is off. If sharing grows, prefer `st.login` with an OIDC provider to maintaining password code. | M | Low now |
| I2 | **Least privilege for the external trigger (owner step).** All three workflows declare their permissions. Check that the token cron-job.org uses is fine-grained, limited to this repository and to Actions, and has an expiry date. | S | Medium |

### J. Streamlit UI and UX (added 9 December 2026)

From a page-by-page review of the Streamlit dashboard on desktop and on a 375 px phone. The detailed list, with all 37
page items, is in `docs/research/2026-12-ui-ux-review.md`. Where an item overlaps an E item, the J item is the more
specific version.

**Bugs: wrong numbers or text on screen today**

| # | Item | Effort | Value |
|---|---|---|---|
| J1 | **Forecast, back-test explorer: "MAE €nan".** On first load it says "Production ensemble was closest in this week (MAE €nan)". The default window is the last 7 days, where that model has no back-test value, and `min()` still picks it (`app/views/3_Forecast.py:171`). Score only models with values in the window; say so when none has. | S | High |
| J2 | **Forecast: wrong subtitle.** The same chart is subtitled "Final holdout: Aug–Oct 2026" for a window in late November. Name the period the window actually covers. | S | High |
| J3 | **Forecast: two names for the band.** The legend says the range comes from "LightGBM quantiles"; the page header says the ranges are "adaptive conformal". Use the true source in both. | S | Medium |
| J4 | **Beat the Model: two hour scales on one screen.** The chart axis counts hours `01…22`, the buttons `00…23`. A player who reads "07" on the chart and taps "07" picks the wrong hour. | S | High |
| J5 | **Beat the Model: the wrong opponent.** Your plan is compared with "LightGBM", but the forecast actually used is the ensemble of four models. | S | Medium |
| J6 | **Home: "Eight pages".** The app has 13 pages besides Home. Count them from the navigation instead of writing a number. | S | Low |

**Problems on many pages: fix once in `app/theme.py`, applies everywhere**

| # | Item | Effort | Value |
|---|---|---|---|
| J7 | **One way to write an hour.** Five are in use: `01:00…00:00`, `0:00`, `0, 3, 6`, `00…23`, and "cheapest at 00:00". One helper for labels and axes, with the convention (hour-ending or hour-starting) stated once. | S–M | High |
| J8 | **One way to write a number.** The same price shows as €352 and €351.7; negative prices as "€-79" and "−€79"; percentages as "80 %" and "37%". One formatter for money, signs and percentages. | S–M | Medium |
| J9 | **Arrows that say good or bad.** A ▼ looks the same whether a price fell (neither good nor bad) or the forecast error fell (good). Keep direction and judgement apart: neutral arrows for prices, colour plus a word for good or bad. | S | Medium |
| J10 | **No jargon in headlines.** "Spearman ρ" and "6.14e-31" belong in a detail line or a tooltip; the headline says it in words. | S | Medium |
| J11 | **No developer commands on user pages.** `python -m src.predict_next_day` and similar move to About / Method. | S | Low–Medium |
| J12 | **Numbers that seem to contradict each other.** The solar trough is €44 in a headline and €36 in the chart below, because they use different definitions. Use one definition, or name both. | S | Medium |
| J13 | **Low confidence changes the page.** The live check says "Re-test" today, yet the Brief, Forecast and Home look as they do on a good day. One shared banner, driven by `reports/live_alarm.json`, on every page that shows tomorrow's forecast. | S–M | High |

**Page by page (the larger of the 37 items)**

| # | Item | Effort | Value |
|---|---|---|---|
| J14 | **Overview opens with tomorrow's forecast again** instead of the market history it is meant to show. | S | Medium |
| J15 | **Trader Brief:** the confidence check comes right after the headline, and the "Spike watch" list of 14 single hours becomes ranges. | S | Medium |
| J16 | **Model Lab shows two leaderboards that name different winners.** Say which question each answers, or merge them. | S–M | Medium |
| J17 | **Cross-Border:** one chart's time axis runs into 2027, past the end of the data. | S | Low–Medium |
| J18 | **Grid & carbon defaults to 6 December** without saying why it is not the latest day. | S | Low–Medium |
| J19 | **Battery:** five sliders, and moving one can start a solve of about 30 seconds. Collect the settings in a form with one Apply button, or cache the solves. | M | Medium |
| J20 | **Beat the Model:** the plan is set by tapping a grid of 48 small hour buttons. Use two range pickers (charge, discharge) with a large touch target. | M | Medium |

**Structure, phone, speed, accessibility, the two front ends**

| # | Item | Effort | Value |
|---|---|---|---|
| J21 | **Five sections instead of 14 pages:** Today, Market, Model, Battery, About, all in the top bar, with redirects so old links keep working. Tomorrow's forecast is shown on four pages today; it gets one home. Replaces E7. | M–L | High |
| J22 | **The phone's first screen.** It is all title and intro now. KPI cards two per row, a shorter intro, and a bottom tab bar for the sections. Extends E6. | M | Medium |
| J23 | **Redraw only the section that changed** (`@st.fragment`). Done in phase 1 for seven controls (commit 1a61542): for example the Forecast page's live day, 1.0 s to 0.06 s per click. Apply the same to new controls. | S | Done |
| J24 | **Accessibility.** Screen readers read symbols such as ▲ ✕ ⚡ aloud: hide them from assistive technology and give the meaning in text. Some meanings are shown by colour alone: add a word or an icon. | S–M | Medium |
| J25 | **Two front ends, two roles.** Decide that the Next.js site (`web/`) is the public product and Streamlit the internal analysis tool, and generate both colour palettes from one shared file. Needs the owner's answer to question 2 (section 6); supersedes the colour part of E9. | M | Medium |

---

## 4. Order of work

**Phase 1: quick and low risk (this week)**
A1 the watchdog window and auto-close · A2 ops issues that clear themselves · A3 the clock change · E4 live first on Home ·
E1 lazy tabs in Model Lab · E3 cheaper reruns · E11 time zones · F10 zero warnings · G1 a short README · F6 one Python.

**Phase 1b: UI bugs and the shared formats (right after phase 1, about a week)**
J1–J6 the bugs on screen · J13 the low-confidence banner · J7/J8 one way to write hours and numbers · J9 arrows · J10/J11 jargon and developer commands · J12 one definition per number · J14/J15/J17/J18 the small page fixes · J24 accessibility.

**Phase 2: foundations (the next two to three weeks)**
B1/B2 the as-of record and the parity gate · A4 ENTSO-E resilience · A6 the Monday retrain · E2 the speed budget · F1/F3
types and named errors · F7 faster tests · D1/D2 the band watch rule and the record by day type · C7 the Model Confidence
Set · G2/G3 the diagram and the runbook.

**Phase 3: forecasts and product (January–February 2027, around the shadow decision)**
C1–C6 as one ADR-0004 registration with a shared decision date and Holm · E5 the fan chart (after C2/C3) · J21 five sections (replaces E7) · J22 the phone · J16/J19/J20 the larger page changes · J25 the two front ends (after question 2) ·
A7 a smaller repository · F4/F5 the module split and translations · H1–H3 alerts, the data feed, the live battery view.

**Owner steps, any time:** A5 the health-check secret · I2 the token check · the cron-job.org time zone (A3).

**Fixed dates**
- About 5 Jan 2027: the reliability window no longer contains the late-November misses.
- About Feb 2027: the December shadow registration (`mix`, `gas_lgbm`) decides at 60 counted days.
- 28 Mar 2027: summer time starts (A3 must be done before then).

---

### Status (10 Dec 2026, end of the overnight run)

| Phase | Done (branch `feat/phase1-quick-wins` unless noted) | Not done, and why |
|---|---|---|
| 1 | All ten items | — |
| 1b | J1–J15, J17, J18, J24 | — |
| 2 | A4 (a) weekly ENTSO-E canary in CI, (b) per-input table in the runbook · A6 · D1 · D2 · C7 · E2 · F1 (26 modules typed) · F3 (a ratchet test, not a rewrite) · F7 · G2 · G3 · **B1 and B2 on their own branch `feat/b2-parity`** | A4 (c) is research only. **B1 and B2 are on `feat/b2-parity`** (not in PR #52): measured first, a year of weather vintages is about 3 MB as per-day Parquet (25 MB as CSV; 12 weather columns), so B1 stores the other inputs that way |
| 3 | F5 (translations both ways, 22 dead entries removed) · J16 · J19 · J20 · H1 (alerts in the brief) · H2 (feed schema and docs) · H3 · plus a fix found by CI: the dashboard now runs on `app/requirements.txt` alone, with a test | C1–C6 need one ADR-0004 registration with the owner (they add shadow models to the daily run). E5 waits for C2/C3. J21, J22, J25 wait for questions 1 and 2. F4: `app/theme.py` is split on its own branch `feat/f4-theme-split` (on top of this PR; the other four large modules are not split yet). C1 and C3 are registered (owner's go, 10 Dec; `docs/experiments/2026-12-shadow-adr0004.md`): the band's CV arm ran (score 105.1 vs 106.0, DM p 0.21: not adopted, goes to the shadow) and both run as shadows from the first daily run after merge, on branch `feat/c1-c3-shadow`; decision at 60 counted days. C2, C4 and C5 were left out by the owner. A7 changes what the daily workflow commits: not unattended |

Decisions taken without the owner, with the reason:
- **F3**: the 13 broad `except Exception` stay. Each sits at a boundary (a network call, an optional step) where the run must go on; narrowing them unattended could turn a tolerated failure into a failed daily run. A test now stops new ones.
- **A6**: the retrain starts *after* publishing, never before, so a missed Monday never delays the forecast.
- **J7**: every page uses Sofia-time delivery periods ("17–18"); Beat the Model moved from CET to match.
- **B1** stores the other inputs as one Parquet file per delivery day in git (`reports/vintage/`), append-only, within the rule that generated data stays in git until `.git` passes 500 MB (a fresh clone was 34 MB on 10 Dec, growing about 0.9 MB a day; see A7).
- **B2** is report only. A difference never stops the forecast until 14 days have been checked; the owner decides then. It is on a separate branch because it adds two steps to the daily run.
- **J20**: a charge or sell block is now two *consecutive* hours (before, any two hours). It matches how a 1 MW / 2 MWh battery runs and makes two large sliders possible; the settlement is unchanged.
- **H1** adds no new channel: alerts lead the existing brief. A separate push message is the owner's decision.
- **H2** promises that v1 keeps being written for 60 days after a breaking change is announced.
- **F4 (10 Dec, branch `feat/f4-modules`)**: modules are split only where there is a seam. The fuel and gas downloads left `src/ingest.py` for `src/ingest_fuels.py` (their own sources, key and retrying GET; `src/ingest.py` re-exports them), 463 → 331 lines. `src/ml_plus.py` is not split: its `main()` is the training run, one pass over shared state with no fast test, and moving it unattended risks the production models for little gain. The Battery and Forecast pages stay single scripts (sections that share the simulated days). Instead a ratchet test (`tests/test_module_size.py`) caps each large module at about its size today and every new module at 450 lines. `app/theme.py` was split after the J21 header merged (12 Dec, branch `feat/f4-theme-split-2`): 893 → 561 lines, with charts, tables, hours and trust signals in `theme_charts.py`, `theme_tables.py`, `theme_hours.py` and `theme_trust.py`. `theme.py` re-exports every name, so pages still call `T.<name>`; a check confirmed all 84 top-level names resolve. Its cap is now 580.
- **E2 budgets** (20 s to the first content block, 45 s until the page is done) are about 5–10× the local times, so a shared CI runner does not fail them by chance.

## 5. Not recommended

- **Rewriting the dashboard in another framework.** Streamlit 1.66 has what the speed items need (E1, E3).
- **Heavy MLOps platforms** (a tracking server, orchestration clusters, paid monitoring). One maintainer and one daily job:
  the manifest, the step log and the issues cover it.
- **Label-free performance estimation** (NannyML and similar). Real prices arrive every day, so the live record measures
  performance directly.
- **More fuel or capacity features, BG-only deep models, band variants tuned on past live days**: tested or ruled out in
  the research plan.

---

## 6. Questions for the owner

**J21 (and the J22 bottom bar) on branch `feat/j21-sections`:** five sections (Today, Market, Model, Battery, About) in the header, the section's pages as a row of tabs, the "All pages" menu grouped by section, and on phones a bottom tab bar. Every page keeps its URL, so old links need no redirect. Tomorrow's forecast has one home: the Forecast page, now in Today, with the clock and "Ask the market" moved there from the Overview; Home keeps three summary numbers and links to it, the Trader Brief keeps its decision chart and links to it for the hourly detail. J22 on phones: two KPI cards per row, the headline before the intro, at most two meta chips.

**Answered on 10 Dec 2026:**
1. Only the owner today; other people later. So navigation must work for a first-time visitor: J21 and J22 go ahead, J21 first.
2. Streamlit only; no other hosting. The UI and navigation must be impressive and clear for everyone. **J25 is dropped**; `web/` stays as it is, not deployed.
3. Private (invited viewers) until the results are good. **I1 waits.**
4. Pooled model as a shadow now, with the hour-and-side band, in one registration (`docs/experiments/2026-12-shadow-adr0004.md`).


1. **Who uses the app, and for what, each day?** This orders J21 (five sections), J22 (the phone) and E8 (the morning start).
2. **Which front end is the main one:** Streamlit, the Next.js site, or both with separate roles? The proposal (J25): Next.js is the public product, Streamlit the internal analysis tool, both coloured from one shared file.
3. **Will the app be shared beyond invited viewers?** That decides I1.
4. **Run the pooled model as a shadow now (C1), or register C1–C6 together** in one batch with one decision date?

---

## Sources

- ENTSO-E Transparency Platform (transition notice): https://transparency.entsoe.eu
- Data gaps reported by data users (dates unclear): https://eex-transparency.com/news/market-information/detail/outage-of-solar-and-wind-power-data-provision ·
  https://community.openhab.org/t/entsoe-binding-4-0-0-0-4-3-0-0/149699?page=9
- GitHub scheduled workflows and external triggers: https://runhooks.app/blog/github-actions-scheduled-workflows-unreliable/ ·
  https://github.com/orgs/community/discussions/27130
- Streamlit performance: https://docs.streamlit.io/develop/concepts/design/performance · advanced dashboards (parallel
  fragments, background cache refresh): https://docs.streamlit.io/develop/concepts/design/dashboards · fragments:
  https://docs.streamlit.io/develop/concepts/architecture/fragments.md · lazy tabs: the `st.tabs` docstring in the installed
  Streamlit 1.66.1 (`streamlit/elements/lib/mutable_tab_container.py`)
- Streamlit Community Cloud sleeping apps: https://discuss.streamlit.io/t/why-do-my-deployed-streamlit-apps-go-to-sleep-after-24-hours-and-how-can-i-prevent-it/123337
- Streamlit sign-in (OIDC): https://docs.streamlit.io/develop/concepts/connections/authentication
- pandera (DataFrame contracts): https://pandera.readthedocs.io/
- Quantile Regression Averaging and variants: https://arxiv.org/html/2302.00411v3 · https://arxiv.org/pdf/2402.07559
- Model Confidence Set in electricity price forecasting: https://arxiv.org/html/2602.16527v1
- CRPS learning and BOA (`profoc`): https://cloud.r-project.org/web/packages/profoc/index.html
- Communicating forecast uncertainty (fan charts): https://www.bankofengland.co.uk/working-paper/2026/anchors-aweigh-the-effect-of-communicating-forecast-uncertainty
- Label-free performance estimation (why it is not needed here): https://github.com/NannyML/nannyml
- IBEX, for a second price source: https://www.europex.org/members/ibex/
