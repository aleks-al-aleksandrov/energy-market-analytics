# Changelog

What changed, newest first, with the reason and the measured effect of each change. Decisions are recorded in
[docs/adr/](docs/adr/), pre-registered studies in [docs/experiments/](docs/experiments/), and the plan these changes come
from in [docs/research/2026-12-software-improvement-plan.md](docs/research/2026-12-software-improvement-plan.md).

## December 2026: the outage of 21 December

- **What happened.** From 09:10 UTC on 21 Dec GitHub refused to start any job (account payment or spending limit), so there is
  no live forecast for 23 Dec. The code was not at fault, but our own CI had used most of the month's Actions minutes, and the
  watchdog, which runs on the same service, could not report it.
- **CI runs what a change can break** (`src/ci_scope.py`), after lint passes; a newer push cancels the older run; a merge re-runs
  lint and the fast tests only. Dependencies, CI itself, unknown paths, the weekly run and manual runs still run everything.
- **Vulnerabilities without a fix get a dated exception** (`scripts/audit_deps.py`): pillow (CVE-2026-137940) and lightgbm
  (CVE-2026-92786) until 15 January 2027, each with the reason it cannot be reached here. The scan for leaked keys now runs
  first, so such an alert cannot skip it. sqlparse 0.6.0 -> 0.6.1 (CVE-2026-112307).
- **The web app's packages are audited too.** Nothing checked them, and the lint tools had eight known vulnerabilities (one
  critical, in cross-spawn on Windows); what visitors get had none. All eight are fixed, and Next.js is 16.5.1.
- **One retrain a week.** A Monday schedule that GitHub starts hours late no longer repeats the catch-up retrain
  (`src/schedule_guard.py`); on 14 Dec the repeat took 47 minutes.

## December 2026: did the live run feed the model what the back-test would? (B1, B2)

- **Every input of the delivery day is recorded as the run saw it** (`src/vintage.py`): weather forecast, capacities, fuels and the
  neighbours' forecasts join the prices and TSO forecasts, one small Parquet file per day (about 3 MB a year).
- **A daily parity check** (`src/parity.py`, report only): the next run rebuilds yesterday's features through the back-test path from
  that record and compares them hour by hour. It runs last, after the forecast is written, and adds about a minute. After 14
  checked days a feature that differed on 3 or more is a defect; the rule was fixed on 10 December, before any result.
- **A test that a daily run's files are published.** The first version of the check wrote a file the workflow never committed, so on
  GitHub it would have found nothing to compare, every day, without an error. The test also found that
  `reports/data_validation.csv` was published only on Mondays; it is now published daily.

## December 2026: phase 1 of the improvement plan

- **Ops issues close themselves** (`src/ops_issues.py`). The watchdog checks only from 10:30 to 12:00 Brussels time, so a
  backup run that GitHub starts hours late stays quiet (on 7 Dec one ran after midnight and opened a false alarm). "No live
  forecast for D" closes once D's forecast exists; the reliability and live-alarm issues close once their condition clears.
- **The schedule survives the clock change.** The external jobs run in Brussels time (09:40 and 10:10, watchdog 10:40;
  `src/settings.py`, docs/ops/external-trigger.md). `tests/test_schedule.py` checks them and GitHub's UTC backups in winter
  and summer; it moved the 09:23 UTC backup to 09:13. Owner step: switch the cron-job.org jobs to Europe/Brussels before
  28 March 2027.
- **Home leads with the live record**, with the back-test next to it, and times say "Sofia time".
- **Faster dashboard.** Model Lab draws only the open tab (a warm rerun takes 0.6 s instead of 1.8 s). Seven controls that
  change one section redraw only that section (for example the Forecast page's live day: 1.0 s to 0.06 s). Model Lab's
  "Where next" footer showed only once per server process; it now shows every time.
- **One Python, checked** (`.python-version`, `tests/test_toolchain.py`). The daily run installs with uv: about 20 s
  instead of 1 min 45 s, with pip as the fallback.
- **A shorter README**: the live record first, and this changelog moved out of it.

## December 2026: engineering upgrade (ADR-0003)

Decisions and reasons are in [ADR-0003](docs/adr/0003-software-quality-upgrade.md). The owner's how-to is in
[docs/ops/quality.md](docs/ops/quality.md). None of this changes the model or its numbers. It changes how a bad day is
handled and how a result can be checked.

- **The daily run is a list of named steps** (`src/steps.py`). Each step is recorded with its status, time and error type
  in `reports/run_manifest.json` and `reports/run_log.csv`, and the GitHub job summary shows them as a table. Optional
  steps are skipped when time runs short before gate closure.
- **A forecast is always published.** If the ensemble fails, the LightGBM model is used, and if that fails too, a naive
  copy of the last week. The forecast file says which (`model_used`), and the dashboard and morning brief say so too.
- **Model files are checked before loading** (`src/registry.py`). Every pickle's SHA-256 is recorded in git. A bundle
  carries a schema number and its library versions, and an old bundle is upgraded in a declared way.
- **Reliability target**: the live forecast is complete by 11:30 Brussels on D-1 on 98 % of the last 30 days
  (`reports/slo.json`, Model Lab, Monitoring tab). A watchdog workflow opens an issue if tomorrow has no forecast by 09:20 UTC.
- **Data checks before the model runs**: quality gates per source (`src/quality.py`), a check that live features look like
  training (`src/skew.py`), contracts for the published files (`src/contracts.py`), and an as-of view over the input
  vintages (`src/asof.py`).
- **Pre-registered studies are audited** (`src/experiments/harness.py`). Git history shows each registration was committed
  before its results. Settings are typed in one place (`src/settings.py`). A cache skips walk-forward refits that would give
  the same result.
- **One definition of the live record** (`src/readmodels.py`), used by the dashboard and the API. They used to disagree on
  which days count.
- **Tests**: 292 tests, now including an end-to-end daily run on synthetic data, golden features, property-based leakage
  search, and Bulgarian translation coverage. A browser job in CI opens every dashboard page and runs an axe accessibility
  check.

## December 2026

- **The live forecast never had tomorrow's wind/solar forecast. Measured, and fixed by a rule fixed in advance**
  ([pre-registration](docs/experiments/2026-12-live-res-forecast.md), `src/experiments/live_res_forecast.py`,
  `reports/live_res_forecast*.csv|json`). ENTSO-E's day-ahead wind and solar forecast for Bulgaria comes out **after gate
  closure**: it was missing in all 30 live runs from 6 November to 5 December (fetches from 04:18 to 16:51 UTC), the
  11:10 UTC fetch of 3 December did not have it, and a query at 15:37 UTC on 5 December did. The live pipeline then
  computed the residual load as the load itself, which is worse than leaving it missing. Replayed on the walk-forward CV
  months (Jul 2024 – Jul 2026, weekly refits, every member of the production ensemble) with the inputs a ~09:00 UTC run
  actually has, the cost is **€3.42/MWh of MAE**: €21.34 with complete inputs against **€24.76 live** (DM p < 0.001). LightGBM
  went from €22.5 to €26.3, the level-adjusted member from €23.3 to €28.4, and LEAR from €21.6 to €27.1. Three fixes were
  tested under the usual rule (CV MAE at least €0.10 lower than production under live inputs, Diebold-Mariano p < 0.05):

  | Candidate (CV, live inputs) | MAE | vs production |
  |---|---|---|
  | production as it was | 24.76 | |
  | (a) drop wind/solar and the residual-load features | 21.71 | −3.05, p < 0.001 |
  | (b1) yesterday's wind/solar forecast for the same hour | 21.57 | −3.19, p < 0.001 |
  | **(b2) wind/solar estimated from the D-1 weather forecast** | **21.41** | **−3.35, p < 0.001** |

  All three pass. The rule picks the lowest CV MAE, **(b2)**, so it is now in production (`src/res_proxy.py`). It uses one
  LightGBM per series on the Open-Meteo forecast already ingested, refitted each month on earlier months only, in training
  and live alike. The model bundle is refit on it at the next run (registry schema 3). The realistic CV MAE of what runs is
  now €21.41, close to the €21.34 the back-test used to report for inputs the live run never had. *Reported only:* holdout
  Aug–Oct 2026 (not untouched) €24.17 vs €26.19, November 2026 €33.30 vs €35.66. There (a) was as good or slightly better
  (€24.13, €32.80), so the three are close. *Disclosure:* a one-month timing smoke test (March 2026) printed member errors
  before the pre-registration was committed; the rule had been written before it and was not changed.
- **The load forecast and the run time.** The BG load forecast for D was missing in every fetch at or before 05:52 UTC
  (7 runs) and present in every fetch at or after 08:50 UTC (18 runs). The logs have no fetch in between, and the legal
  deadline (Reg. 543/2013 art. 6.1(b)) is two hours before gate closure, 10:00 Brussels time. Its last CET hour is always
  missing: it belongs to the next Sofia day, which the TSO publishes a day later. With the old model a missing load forecast
  did not matter on CV (€24.34 vs €24.76). With the weather-based wind/solar it costs **€2.56/MWh** (€23.97 vs €21.41).
  Because the guard stops every run after the first one that publishes, the 05:40 UTC trigger, which published on 2, 4 and
  5 December, locks in a forecast without the load. **Recommendation:** set the external triggers in Europe/Brussels time
  at **09:40** (08:40 UTC in winter; its fetch at about 08:50 UTC had the load on all 18 days observed) and **10:10** as a
  retry, which leaves about 2 hours before gate closure. Drop the 05:40 UTC trigger, and move or drop the GitHub backup
  crons at 04:23 and 06:23 UTC for the same reason. The cost is less protection against a slow cold start, now rare since
  the state is kept in the `pipeline-state` release. Summer timing (gate closure 10:00 UTC) has not been observed yet.
  *Done 6 Dec 2026:* a run before the last chance (gate closure minus 150 min, 08:30 UTC in winter) that finds no load
  forecast for D now publishes nothing and leaves the day to a later run, so an early trigger or the Monday 03:00 UTC
  retrain can no longer lock in the weaker forecast; from the last chance a run publishes whatever it has. The GitHub
  backup crons are now 08:53 and 09:23 UTC, and the external triggers are documented at 08:40 and 09:10 UTC.
- **Month-end ingest bug fixed** (`src/ingest.py`). On the 28th–31st, `run_all --ingest-only` (end = today) stored the running
  month as finished (1st to today is at least 27 days), so the forecast step never downloaded it again. The live runs of
  28–30 November had **no load, wind or solar forecast for D-1 or D** at all. Now only a whole calendar month that has
  ended is stored for good, and a recent stored month whose data stop early is fetched again.
- **Live alarm with a rule fixed in advance** (`src/live_alarm.py`). Every day it checks the last 30 scored live days (at
  least 20). *Re-test* if the model is clearly worse than naive (the 95 % bootstrap interval of its skill lies below 0) or the
  band covered less than 71 % (its worst 30-day stretch in the back-test); *watch* if skill is below 0 or coverage below
  75 %. Days that ran with missing prices are not counted. A *re-test* opens a GitHub issue and never changes the model by
  itself. First reading (21 days to 27 Nov): skill +15 % (95 % interval −8 % to +32 %, back-test 26 %), coverage 62 %, so
  **re-test, because of the band**.
- **Band re-test after the alarm** (`src/experiments/band_retest.py`). Cause: the adaptive band carried its state over from the Aug–Oct
  surge, so its lower edge sat too high when prices fell in November (27 % of live hours below the band), and with step 0.05
  it recovered about one point a day. Seven variants under the same pre-set CV rule as the earlier band experiment: only
  **step 0.10** passed (CV worst 30 days 73.1 % vs 71.0 %, width +1.7 %; step 0.20 was 5.5 % wider and failed). It is now in
  production. Replayed on the 12 live days, no variant reaches 80 % (step 0.10: 60 %, production 62 %), because the live
  misses came from the forecast's level, not from the band's width.
- **Dashboard pass: one set of numbers, no watermark.** Every headline now reports the model that actually runs (the adaptive
  ensemble), not the older LightGBM or the static blend: home, Trader Brief, Forecast, Model Lab and Battery read the same
  helpers (`theme.production_backtest()`, `theme.live_record()`), and every live figure leaves out the days whose forecast ran
  with missing input prices, so the Trader Brief, Forecast and Guide pages agree (22 days, MAE €49.7 vs naive €54.0). The battery
  study adds the production forecast's schedule (€101.5k per MW-year, 89 % of perfect). The watermark, copy guard and blur are
  now off by default (and later removed; see [Access](README.md#access)). Smaller fixes: the weather page no longer
  says perfect weather "improves" the error (it was €0.09 worse, within noise); Model Lab marks a significantly *worse* model
  as worse instead of "not significant"; the daily TTF figure uses the daily snapshots (it had stopped at 8 November);
  signs use a real minus; the ensemble-member comparison waits for 7 common live days; and the Trader Brief's action list,
  which had stayed in English, is translated into Bulgarian.
- **Architecture decision: run reliability and data timing** ([ADR-0001](docs/adr/0001-daily-run-reliability-and-data-state.md)).
  The four live-record failures were orchestration and data-timing problems, not storage problems, so no database was added.
  *External trigger:* a free scheduler calls GitHub's dispatch API at fixed times ([setup](docs/ops/external-trigger.md));
  GitHub's own schedules stay as a backup, and a dispatched run stops at the guard unless started with `force`.
  *Input vintages* (`src/vintage.py`): every run logs when each recent price and each TSO forecast was first seen, and every
  later revision, so a late ENTSO-E publication becomes a recorded fact. *Scorecard* (`src/scorecard.py`, Model Lab ›
  History): fixed windows for every model and live model version, with MAE, RMSE, bias, skill and **spike error** (the most
  expensive 5 % of hours). It shows where the live model falls short: +26 % skill in the CV back-test (+15 % on spike hours),
  but +8 % over 22 live days and −26 % on spike hours. BigQuery is deferred to a read-only mirror once billing with a budget
  alert exists.
- **Pipeline state no longer depends on the Actions cache.** On 3 December a night of twenty Dependabot pull requests, each
  saving a ~660 MB pip cache, pushed the repository past GitHub's 10 GB cache limit. GitHub evicted the pipeline's raw data
  and models, so the next run downloaded and retrained from scratch for 3.5 hours and missed gate closure by 10 minutes.
  Now every successful run also stores both as assets of the pre-release `pipeline-state`, restored when the cache is empty.
  CI saves dependency caches on pushes to main only, and Dependabot opens one grouped pull request per ecosystem.
- **Daily-level correction, tested and rejected** (`src/experiments/level_experiment.py`). The live investigation split the error into
  the within-day shape, where the ensemble beats naive, and the daily level, where it lost. Seven corrections on top of the
  production forecast (remove the last 7 or 3 days' level bias in full or half, pull the level 25 % or 50 % toward yesterday's
  price, or take the level from the members with the best recent level), under the project's usual rule fixed before the run:
  CV MAE at least €0.1/MWh lower and Diebold-Mariano p < 0.05. **None passed.** Every bias and anchor correction was
  significantly worse on the CV months (by €0.3–1.9/MWh), because in the back-test a day's level error carried over little to
  the next days. The level-weighted variant tied (€21.35 vs €21.35). On the 22 live days it would have been €3.4/MWh better,
  but live results are reported only, so it stays a candidate, not a change.
- **Surge signals, pre-registered, tested and rejected** (`src/experiments/surge_experiment.py`,
  [registration](docs/experiments/2026-12-surge-signals.md), committed before the run). Three new input groups were tried
  on the LightGBM member, all known at gate closure:
  - *Regional tightness:* neighbour price levels of D-1, their jump against the past week, and coupling with RO and GR.
  - *Generation mix of D-2:* nuclear and lignite availability, gas, hydro.
  - *Hydro reservoir level:* new ENTSO-E download, published with a 14-day lag.

  **None passed** the usual rule (CV MAE at least €0.1/MWh lower and DM p < 0.05). The best, generation mix, was €0.13 better
  on CV (p 0.36), and no variant cut the CV spike error by more than €1.3/MWh. In the October surge the LightGBM member (production features) ran €29/MWh low on average, and the new inputs did not close that gap. Disclosed: the battery-storage feature had no data in
  the CV period, so generation mix effectively tested 7 features.
- **Band that follows volatility and reaches surges, pre-registered, tested and rejected** (`src/experiments/band_tail_experiment.py`,
  [registration](docs/experiments/2026-12-band-volatility-tail.md), committed before the run). Four variants ran through the
  production adaptive update: scores scaled by last week's price volatility or by the ensemble's recent error, an upper edge
  anchored at the highest member forecast, and both. Same rule as the earlier band tests (CV months only). **None passed**:
  all reach 80 % on CV, but none lifts the worst 30-day coverage (best 73.2 % vs 73.1 %), and the scaled ones are 3–4 % wider.
  On the most expensive 5 % of CV hours every variant covers only 55–58 %, and on the 12 live days with a logged band it is 0 %. So surges are a
  forecast-level problem: a band built from past errors cannot reach them. Production unchanged.
- **Trust signals next to tomorrow's forecast** (Forecast and Trader brief): a confidence tile driven by the pre-set live
  alarm (on track / watch / re-test, with the live skill and band coverage behind it), and the last scored day's error
  against the naive baseline with a 14-day trend. Both read the same files as the live track record.
- **Excel download of tomorrow's forecast**: hourly and 15-minute sheets plus an "About" sheet; it follows the same switch
  as the CSV downloads.
- **Two live-record failures found and fixed.**
  - *Late runs:* GitHub started the 08:00 UTC daily job between 16:40 and 20:54 UTC on 27–30 November, after the 12:00 CET
    gate closure, so 28–30 November do not count as live, and 2 December got no forecast at all. The workflow then got three
    schedules before gate closure (04:23, 06:23, 08:53 UTC; since 6 December 08:53 and 09:23 UTC behind the external trigger),
    and a guard job (`src/schedule_guard.py`) stops every run after the first one that published a live forecast.
  - *Missing prices:* ENTSO-E had not published the prices for 28–30 November when the 1 December forecast ran. The newest price
    features were empty, and the forecast came out about €100/MWh too low in every hour. A recent month cached with missing
    price hours is now downloaded again, and missing recent prices are filled with the same hour of the newest day that has
    one (`src/gaps.py`). That fill was tested first (`src/experiments/gap_experiment.py`, rule written before the run): over the 365 days
    before the training cut-off, removing one to three days of prices raised the LightGBM error from €8.6 to €68–76 when the
    gaps were left empty, and only to €18–23 when they were filled. Those days are inside the training period, so the absolute
    errors are optimistic; both treatments use the same model on the same days. Every affected forecast now carries
    `price_gap_hours`, and the Forecast and Trader brief pages show a warning.
- **Band from the ensemble's disagreement, tested and rejected** (`src/experiments/band_experiment.py`). Five bands ran through the same adaptive
  update; the rule (CV coverage within 1 point of 80 %, worst 30-day coverage at least 1 point better, at most 5 % wider) was written
  before the first run. All reach about 80 % on CV and none improves the worst 30 days enough, so production stays. The four models
  tend to miss together, so their spread adds little.
- **Is 80 % really 80 %?** Model Lab now shows band coverage by weekday and season: 77–83 % on every CV slice.
- **Second baseline in the live record**: "same hour, same weekday last week" next to "same as yesterday" (from the next daily run).
  The Forecast page also shows the band's live coverage since the adaptive band went live on 17 November.
- **Model history** (Model Lab → History): every model version in production with its live score, and every adopt/reject decision with
  the rule behind it.
- **Grid fee** on charging in the battery simulation (default 0, since Bulgarian storage tariffs depend on the connection contract).
- **"How to read this"** page for non-technical users, written around tomorrow's real forecast.
- **Grid & carbon** page: pick any hour of the last two weeks and see the regional price map with the net flow on each border, Bulgaria's
  generation mix, its production-based carbon intensity (IPCC life-cycle factors) and its renewable and carbon-free shares, plus whether the
  cleanest hours are also the cheapest (`src/grid.py`). The idea of an hour-by-hour grid view comes from public grid maps such as
  Electricity Maps; the page, data and method here are this project's own.
- **Readability pass (WCAG AA).** Every visible text element of all 13 pages was measured against its real background in
  both themes. Fixed: muted text and secondary ink made stronger (now at least 5.7:1 everywhere), a 12 px floor for labels
  and 14 px for supporting text, dark ink on amber multiselect tags (was white, 2:1), white text on the light theme's main
  button (was 3.3:1), the hour ribbon on Market Overview in the light theme (a generic rule had put dark text on dark cells),
  and 10 px chart labels. `tests/test_contrast.py` keeps every text colour at 4.5:1 or better on every surface.
- **Access, simplified (single user):** the app's own sign-in is now off by default and the screen-capture deterrents
  (watermark, copy block, blur) are removed; the private Streamlit app and private repository remain the access control.
  The page background is flat, without the glow. See [Access](README.md#access).
- **Security**: sign-in lock-out shared by every session (a page reload no longer resets it), doubling locks, a pause after a burst of
  failures across accounts, 30-minute idle and 12-hour absolute session limits, a sign-in log; optional screen-capture deterrents
  (since removed), an optional switch to hide CSV downloads, three vulnerable pins bumped
  (tornado, mlflow, soupsieve), a CI job with `pip-audit` and a gitleaks secret scan, and weekly Dependabot updates.
- **Roadmap after the alarm** ([ADR-0002](docs/adr/0002-improvement-roadmap-december-2026.md)): six items, each its own
  commit; model items are pre-registered first.
- **Live battery profit tracker** (`src/live_battery.py`, Battery page → *Live days*). Each live forecast schedules a 1 MW /
  2 MWh battery, settled at the published prices, next to yesterday's prices (naive) and perfect foresight. First reading
  (22 counted days to 3 Dec): €2,520 per MW, **52 % of perfect** against 89 % in the back-test; naive €1,918; the forecast
  earned more than naive on 10 of 22 days. The gap is the same surge problem the live alarm found.
- **Morning brief** (`src/morning_brief.py`). After each daily run the workflow posts a short summary as a comment on one
  open issue labelled `daily-brief` (GitHub notifies the owner): tomorrow's base, peak and band, the cheapest and dearest
  3-hour windows, spike risk, the live alarm's reading, the last scored day against naive, and the live battery figure. One
  comment per delivery day, so a re-run does not post twice; a failure never blocks the forecast. Close the issue to pause
  the briefs (the next run opens a new one). **Telegram (optional):** create a bot with `@BotFather`, send it a message, and
  add two repository secrets, `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`; the same brief then also arrives there.
- **Training aimed at surges, pre-registered, tested and rejected** (`src/experiments/surge_training_experiment.py`,
  [registration](docs/experiments/2026-12-surge-training.md)). Rule fixed before the run (ADR-0002): CV surge-hour MAE at
  least €2 lower with DM p < 0.05 on those hours, and overall CV MAE at most €0.10 worse. Recency weighting made surges
  *worse* (half-life 180 days: +€2.0 on surge hours, p 0.003; 730 days: +€0.85); the 90-day version had already failed in
  October. A two-step model (a level-adjusted surge model trained on surge hours, blended in by a calibrated surge
  probability) cut the surge-hour error by €4.8 (97.9 → 93.1), but not significantly (p 0.40), and cost €0.73 on all hours.
  Production is unchanged. A three-month smoke run checked the code before the full run; the rule was not changed.
- **Recalibrating the top of the forecast, pre-registered, tested and rejected** (6 Dec 2026,
  `src/experiments/surge_recal_experiment.py`, [registration](docs/experiments/2026-12-surge-recalibration.md)). When the
  ensemble forecasts a high price, the actual is higher still (CV: top 1 % of forecasts €387 vs actual €419), so two
  monotone layers on the forecast were tested, each fitted on earlier months only: an isotonic fit, and a lift above the
  forecast's 90th percentile. Same surge rule as above. On CV neither passed: isotonic −€1.2 on surge hours (p 0.48) and
  +€0.18 overall; the tail lift −€0.5 (p 0.80), +€0.10 overall. Production is unchanged. Reported only: in Aug–Oct 2026 the
  tail lift cut the surge-hour error by €6.2, but those months were inspected before and cannot decide. Why the gain is
  small: on hours where the forecast itself is in its top 5 %, the bias is only about −€14; most of the −€77 on surge
  hours comes from surges the forecast did not see coming, which a recalibration cannot fix. The largest live surge factor
  found so far is the missing load forecast in early runs (CV surge-hour error €130 without it vs €90 with it), which the
  wait rule of PR #44 removes.
- **Band centred on the forecast, pre-registered, tested and adopted** (7 Dec 2026,
  `src/experiments/band_recentre_experiment.py`, [registration](docs/experiments/2026-12-band-recentre.md)). The 10 % and
  90 % quantile models are LightGBM on the price level, so in a surge they stay near their training range while the
  ensemble does not (8 Dec forecast: ensemble up to €475, raw 90 % line €280–475). The band is now moved by
  (ensemble − a 50 % quantile model trained with them) before the adaptive update. Band rule (unchanged): CV coverage 80.0 %
  (same), worst 30-day CV coverage 73.1 % → 74.3 % (bar: +1 point), width +2.9 % (limit 5 %). Moving it by
  (ensemble − LightGBM point) instead did not pass (+0.7 points). A small gain, not a cure for the 64 % live coverage;
  the live record judges it. The model bundle goes to schema 4 (the daily run adds the 50 % model once, in seconds).
- **ENTSOG gas flows** (`src/entsog.py`): Bulgartransgaz daily physical flows from the public ENTSOG API (national demand,
  Chiren storage, TurkStream, Serbia, Greece, IGB), cached from Dec 2022 and refreshed in the daily run. A gas day is first
  published around 10:00–12:30 CET the next day and revised for days, so every new or revised value is logged with its
  publication time (`reports/entsog_vintage.csv`) and the backtest uses gas day D−3. **As inputs, pre-registered, tested
  and rejected** (`src/experiments/gas_experiment.py`, [registration](docs/experiments/2026-12-gas-flows.md)): demand, its 7-day anomaly
  and net storage withdrawal changed CV MAE by −€0.04 (p 0.65) and surge-hour error by −€0.04 (p 0.36). Reported only: they
  helped in the October surge (−€1.5) and November (−€1.7 overall, but +€4.8 on surge hours); those months were inspected
  before, so they cannot decide. The flows stay logged.
- **DuckDB analytical store** (`src/warehouse.py`): one read-only file (`data/processed/warehouse.duckdb`) with the live
  record, prices and gas flows, rebuilt from the Parquet cache and `reports/` each run and attached to the `pipeline-state`
  release. Its SQL views recompute the live record independently and agree with the dashboard (22 days, MAE €49.7 vs naive
  €54.0). Query it with `python -m src.warehouse "SELECT * FROM live_monthly"`.
- **Spike probability is now a probability** (`src/experiments/spike_calibration.py`,
  [registration](docs/experiments/2026-12-spike-calibration.md)). The spike classifier was trained with balanced class
  weights, which over-states the number: hours it put above 50 % (81 % on average) spiked 49 % of the time. Rule fixed
  before the run: lowest CV Brier score, if it beats production with DM p < 0.05. The same classifier without weights won
  (Brier 0.0385 vs 0.0487, p < 0.001; log loss and AUC also better) and is in production; the daily run refits the live
  spike model once until the next weekly retrain. The pages also disagreed on what "high" meant (8/20 %, 20/50 %, 10 %);
  one scale now applies everywhere, including the morning brief: low below 10 %, medium 10–30 %, high 30 % and above.
- **Shadow forecasts** (`src/shadow.py`, [registration](docs/experiments/2026-12-shadow-forecasts.md)). The two near-misses
  above, the two-step surge blend and LightGBM with gas flows, now run next to production every day without being
  published, and are logged before gate closure (`reports/shadow_log.csv`). Re-testing them on months already seen would be
  searching until something passes; instead they are judged once, at the first 60 counted live days (around early February
  2027), by the rules fixed in the registration. This is the only place where live days can change production, because
  every shadow day comes after the rule was written. Model Lab shows the running record, labelled as collecting.
- **No "if it spikes" price** (`python -m src.experiments.surge_training_experiment --scenario-check`). Before showing the two-step
  model's surge price next to the forecast, it was checked on the hours such a display would cover (spike probability
  10 % or more). This check came after the experiment, decides only what is displayed and changes no model. On CV hours that did
  spike it was €66.5 off against €70.1 for the forecast; on flagged hours that stayed ordinary (about half of them) it was
  €94.0 too high; and in August–October and November it was worse than the forecast even on the spike hours (€53.6 vs
  €31.0; €107.7 vs €67.2). So it is not shown; the reason is in Model Lab under "Training aimed at surges". The spike-alert
  study in Model Lab now uses the same unweighted classifier as the live alert for the level-relative event; the other three
  events keep their balanced weights. Its figures are refreshed by the next weekly retrain.

## November 2026

The first version was honest but fragile: one model refitted monthly, a band that only refreshed weekly, and a dashboard as the
only way to get at the numbers. Every change below was accepted or rejected by a rule written down before the result was known
(`src/experiments/phase1_experiment.py`, `reports/phase1_metrics.csv`).

| Candidate | CV error (EUR/MWh) | CV skill | Aug–Oct 2026 skill (information only) | Verdict |
|---|---|---|---|---|
| LightGBM, monthly refit (previous production) | 22.84 | 21.1 % | 2.7 % | replaced |
| Weekly refit | 22.47 | 22.4 % | 11.4 % | passes |
| Asinh (variance-stabilised) target, weekly refit | 21.95 | 24.2 % | 4.7 % | passes |
| LEAR benchmark (per-hour lasso, the literature's bar) | 21.61 | 25.3 % | 12.9 % | passes |
| **Adaptive ensemble of four** (LightGBM, Ridge, level-adjusted LightGBM, LEAR; weights from the last 14 days of error) | **21.35** | **26.3 %** | 22.0 % | **adopted** |

* **Adaptive ensemble in production** (`src/ensemble.py`). When prices leave the range the trees were trained on, the members
  that can extrapolate take the weight automatically. Weights use only errors known at gate closure.
* **Adaptive conformal band** (`src/calibrate.py`). Each side of the band widens after it misses and narrows when it is too
  cautious, every day, not only at the weekly retrain. In the first live week the old band held the price in only 48 % of hours;
  this is the fix for that.
* **Battery on 15-minute prices** (`src/experiments/battery_quarter.py`). Same 1 MW / 2 MWh battery, every schedule settled at quarter-hour
  prices, January to July 2026: perfect foresight earns 104k per MW-year trading quarters against 94k trading hours, so the
  15-minute market is worth about 10 % more. Scheduling on the forecast plus its within-hour shape earns 82.8k against 79.3k for
  the hourly schedule (EUR 9.5 per day, 95 % interval 7.7 to 12.0), so quarter scheduling is adopted. These figures cover 2026
  only; the 100k headline is the 2024-2026 hourly back-test, a different period.
* **Live scores per model and per quarter** (`src/live_scores.py`). Every ensemble member and the 15-minute forecast are scored
  against published prices each day, next to the hourly track record. The 15-minute log was backfilled from the forecasts
  committed before gate closure since 16 November 2026.
* **Serving layer** (`src/serving.py`): one module builds every payload. A FastAPI service (`api/main.py`) and a static JSON
  export (`reports/api/v1/`, refreshed daily) return the same numbers.
* **Web app** (`web/`, Next.js): a fast bilingual front end with an interactive forecast chart and an in-browser battery planner.
  The Streamlit dashboard is the hosted app; its Forecast page shows the 15-minute forecast and the day's model blend, and its
  Model Lab shows the ensemble against the previous model. The web app is optional and not required for anything.
* **Quarter-hour forecasts** (`src/quarter_hour.py`). The market has cleared in 15-minute products since October 2025, and a
  quarter sits on average about EUR 10.6 from its hour's mean. A second LightGBM predicts that within-hour shape and is added on
  top of the hourly forecast without changing it. Quarter-hour error on the CV months: 24.3 against 25.7 for a flat hour
  (Diebold-Mariano p < 0.001); the hourly band shifted by the shape holds 78 % of quarter prices. Only 13 months of 15-minute
  history exist, so this result is less settled than the hourly ones.
* **Operations:** the forecast workflow publishes fresh prices and state files daily, and opens a GitHub issue if a run fails.
* **Rejected, and recorded:** scheduling the battery on a bias-corrected forecast changed revenue by less than the noise.
  Regional inputs (German prices, neighbours' forecasts) lowered CV error from 20.1 to 19.1 but raised it from 30.0 to 39.9 in
  the surge months, so they are held out of production (`features.HELD_GROUPS`).

Sections further down still describe the first version in detail (tables, experiments, reasoning); where they differ from the
table above, the table above is current.
