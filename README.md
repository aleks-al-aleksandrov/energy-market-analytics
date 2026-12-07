<div align="center">

# Bulgarian Day-Ahead Electricity Market

### Analytics, honest forecasting and the value of flexibility

Hourly price forecasts for Bulgaria that are tested without peeking at the answer, a plain account of what a battery
could earn from them, and a bilingual dashboard (English / Bulgarian, dark / light) that shows every number and every failure.

[![ci](https://github.com/aleks-al-aleksandrov/energy-market-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/aleks-al-aleksandrov/energy-market-analytics/actions/workflows/ci.yml)
[![next-day-forecast](https://github.com/aleks-al-aleksandrov/energy-market-analytics/actions/workflows/next_day_forecast.yml/badge.svg)](https://github.com/aleks-al-aleksandrov/energy-market-analytics/actions/workflows/next_day_forecast.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![streamlit](https://img.shields.io/badge/dashboard-Streamlit-ff4b4b)
![tests](https://img.shields.io/badge/tests-292%20passing-brightgreen)
![license](https://img.shields.io/badge/license-MIT-green)

**[Open the live dashboard](https://energy-market-analytics-1.streamlit.app/)** (private app: Streamlit's own viewer sign-in, see [Access](#access)) ·
[Model card](MODEL_CARD.md) · [Notebooks](notebooks/)

<img src="reports/figures/dashboard_home.png" alt="Home page of the dashboard: tomorrow's forecast price, headline numbers and an hour-by-hour skyline" width="900">

</div>

## Why this project

A forecast only matters if it makes or saves money, and a result only matters if it survives an honest test. So this project:

* builds next-day hourly price forecasts for the Bulgarian (BG) market from **ENTSO-E** and **Open-Meteo** data;
* validates them with **walk-forward cross-validation** (25 monthly folds) and a 3-month holdout (Aug–Oct 2026, inspected while building the ensemble, so no longer untouched); the clean test is the **live track record**;
* converts every forecast into **battery revenue** and compares it with a naive rule;
* reports what **did not** work next to what did, with the rules for adopting any change fixed in advance.

Two layers: **analytics** (what drives BG prices, how BG couples with RO / GR / HU, when prices spike or go negative) and
**machine learning** (LightGBM, Ridge, a neural net, quantile and conformal bands, a spike classifier, SHAP, significance
tests, experiment tracking, drift monitoring).

## Results at a glance

| | Result |
|---|---|
| **Forecast skill** | The production forecast, an adaptive ensemble of four models, beats "same hour yesterday" by **26 %** over 25 walk-forward months (95 % interval 23 to 29 %). The previous single model managed 21 %; the gain is significant (Diebold-Mariano p < 0.001) |
| **Uncertainty** | An adaptive 10 to 90 % band covers **80 %** of CV outcomes and keeps adjusting every day; its worst 30-day stretch is 71 % (fixed-window band: 67 %) |
| **Battery value** | About **EUR 102k per MW-year** with a 1 MW / 2 MWh battery scheduled on the production forecast, **89 %** of perfect foresight (naive rule: 83 %) |
| **Honest caveat** | Aug to Oct 2026 was a price surge beyond the training range. The old model was only +2.7 % better than naive there; the new ensemble is +22 %, but those months were inspected while building it, so they are **no longer an untouched test**. The clean evidence is the live track record, which is still only days long |
| **What did not help** | Fuel and carbon prices, interconnector capacities, plant outages, and bias-corrected battery scheduling. German prices plus neighbours' forecasts helped in normal months but hurt badly in the surge, so they are held back |
| **How it is checked** | 292 automated tests (leakage tests on the feature builder and on every new component, evaluation maths, battery physics, API, every dashboard page), CI on every push for the Python code and the web app, data validation that stops the pipeline on bad inputs, and an issue opened automatically if the daily forecast fails |

Details, tables and the reasoning behind each number are in [Headline results](#headline-results).

## Engineering upgrade (ADR-0003, December 2026)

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

## What changed in December 2026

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
  now off by default (and later removed; see [Access](#access)). Smaller fixes: the weather page no longer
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
  The page background is flat, without the glow. See [Access](#access).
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

## What changed in November 2026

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

## The dashboard

<table>
<tr>
<td width="50%"><img src="reports/figures/dashboard_overview.png" alt="Market overview: tomorrow around the clock, hour ribbon and KPI tiles"><br><sub><b>Market Overview.</b> Tomorrow as a 24-hour dial and an hour ribbon, plus KPIs with sparklines.</sub></td>
<td width="50%"><img src="reports/figures/dashboard_brief.png" alt="Trader brief: forecast turned into rule-based actions"><br><sub><b>Trader Brief.</b> The forecast turned into actions, with how far to trust it.</sub></td>
</tr>
<tr>
<td width="50%"><img src="reports/figures/dashboard_forecast.png" alt="Forecast page: back-test with calibrated band and error heatmap"><br><sub><b>Forecast.</b> Back-test with a calibrated band, next-day card, error heatmap, live track record.</sub></td>
<td width="50%"><img src="reports/figures/dashboard_light_bg.png" alt="Market overview in Bulgarian with the light theme"><br><sub><b>Bulgarian, light theme.</b> Both are one click away in Settings and in the URL.</sub></td>
</tr>
</table>

| Page | What it answers |
|---|---|
| **Home** | What the project is, three numbers computed from the reports, a card for every page |
| **Overview** | KPIs, price chart and calendar; *Tomorrow around the clock* and *Ask the market* |
| **Trader Brief** | Tomorrow's forecast as rule-based actions, a playbook, and warnings when models disagree |
| **Price Drivers** | Residual load, generation mix, fuel and carbon |
| **Cross-Border** | How often BG clears at the same price as RO, GR and HU, and when it decouples |
| **Forecast** | Back-test, calibrated band, next-day card, error heatmap, live track record |
| **Weather** | How much weather forecast error costs in price error |
| **Model Lab** | Leaderboard with significance, regime robustness, SHAP, calibration, classifiers, drift |
| **Battery** | Sliders, costs, Monte Carlo revenue risk, investment view, reserve capacity |
| **Play** | *Beat the Model*: schedule a battery for a past day and see it settled against the models |
| **About** | Method, data, limits and the weekly re-test status |

**Design.** One fixed header with five primary links and an **All pages** menu that always lists every page; theme and language
survive page switches; a validated colour-blind-safe chart palette for each theme; every chart has a *Table view* with CSV
download; WCAG AA contrast, visible focus, 44 px touch targets on small screens, layout down to phone width.
More in [Dashboard details](#dashboard-details).

## Quick start

**Run the dashboard only** (it reads the committed files in `reports/`, no API key needed):

```bash
git clone https://github.com/aleks-al-aleksandrov/energy-market-analytics.git
cd energy-market-analytics
pip install -r app/requirements.txt
streamlit run app/dashboard.py
```

The app's own sign-in is off unless you switch it on (see [Access](#access)).

**Run the web app or the API** (both read the same published payloads):

```bash
cd web && npm install && npm run dev                    # http://localhost:3000  (see web/README.md for deployment)
uvicorn api.main:app --port 8000                        # http://localhost:8000/docs
python -m src.export_api                                # rewrite reports/api/v1/*.json
```

**Re-run the whole pipeline** (needs an [ENTSO-E API key](https://transparency.entsoe.eu/); about 15 minutes for the first download, about 45 minutes for the full model run on a laptop CPU):

```bash
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                                  # add ENTSOE_API_KEY (optional OILPRICE_API_KEY for daily TTF)
python -m src.run_all --plus                            # ingest -> clean -> features -> models -> reports
python -m src.build_notebooks                           # regenerate and execute notebooks/
python -m pytest tests                                  # leakage, maths, physics, dashboard smoke tests
streamlit run app/dashboard.py
```

<details>
<summary><b>All commands</b> (tuning, calibration, experiments, tracking)</summary>

```bash
python -m src.tune --trials 50                          # Optuna (time-based CV; tuning never sees the holdout)
python -m src.calibrate                                 # conformal recalibration of the 10-90 % band
python -m src.robust_experiment                         # regime-robust variants, bootstrap intervals, level-shift episodes
python -m src.battery_study                             # degradation, confidence filter, reserve stacking
python -m src.montecarlo                                # Monte Carlo battery-revenue scenarios + calibration back-test
python -m src.outage_experiment                         # optional: value of (leaky) outage knowledge, CV only
python -m src.retest_optional [--groups]                # are outages testable yet? --groups re-runs capacity/fuels
python -m src.experiments.fuel_experiment                           # optional: do fuel/carbon features help? (CV only)
python -m src.predict_next_day                          # reports/forecast_next_day.csv
mlflow ui --backend-store-uri sqlite:///mlflow.db       # experiment tracking
```

Downloads are cached month by month in `data/raw/` as Parquet, so re-running never downloads a chunk twice.

</details>

## How it works

```mermaid
flowchart LR
    A[ENTSO-E<br/>prices, load, wind, solar, flows] --> C[Clean and align<br/>UTC, hourly, validated]
    B[Open-Meteo<br/>D-1 weather forecasts] --> C
    C --> D[Gate-closure-safe<br/>features]
    D --> E[Models<br/>naive, Ridge, LightGBM, MLP, ensemble]
    E --> F[Walk-forward CV<br/>+ holdout + live record]
    F --> G[Quantiles, conformal bands,<br/>spike classifier, SHAP]
    E --> H[Battery optimiser<br/>+ Monte Carlo revenue risk]
    G --> I[(reports/)]
    H --> I
    I --> J[Streamlit dashboard<br/>EN / BG, dark / light]
    I --> K[Daily forecast +<br/>live track record]
```

The design rule behind everything: **the information set at gate closure (12:00 CET on D-1)**. No same-day actual
quantity is ever a feature, and tests change every future price, flow and weather value to prove the features do not move.

---

## Headline results

Data: 2023-01-01 to 2026-10-31, hourly (33,600 hours). Walk-forward CV covers 25 monthly folds
(2024-07 to 2026-07). The final holdout is 2026-08 to 2026-10. All numbers are in EUR/MWh unless stated
otherwise, and every number below is regenerated by `python -m src.run_all --plus`.


### Market insights (notebook 02, dashboard pages 1–3)

| Question | What the data shows | So what |
|---|---|---|
| Daily shape | Cheapest hour 13:00 (avg 66), dearest 20:00 (181). In May–Aug the midday trough averages 44 vs an evening peak of 202. | Buy or charge at midday, sell into the evening ramp. |
| Residual load | Spearman ρ = 0.57 with price. The median price rises from 13 in the lowest residual-load bin to 169 in the highest. | The residual-load forecast is the key fundamental input. |
| Generation mix | In the dearest 10 % of hours lignite runs +786 MW and solar −1,016 MW compared with the cheapest 10 %. | Lignite and hydro set the evening price; solar sets the floor. |
| Extremes | 410 negative hours, growing from 11 (2023) to 174 (2026 YTD), peaking at 14:00 and in April. Spikes above P99 (330) cluster at 20:00. | Negative prices are a sunny-midday risk; spikes are an evening risk. |
| Cross-border | BG is within €1 of RO in 91 % of hours and of GR in 69 %. Convergence with RO fell from about 92 % (early 2026) to 47 % (Oct 2026). | The region usually sets BG's price, and decoupling is rising. |
| Daily spread | Average daily max−min spread is 158, highest in September (229) and lowest in February (105). | This spread is the battery's revenue pool. |

### Forecasting (notebooks 03 and 04)

| Model | CV MAE (mean ± sd over folds) | CV skill | Holdout MAE | Holdout skill | DM vs naive (holdout) |
|---|---|---|---|---|---|
| Naive: same hour yesterday | 28.9 ± 7.6 | — | 30.8 | — | — |
| Naive: same hour last week | 32.8 ± 10.9 | −13.5 % | 40.0 | −29.6 % | worse |
| Ridge | 24.2 ± 6.7 | +16.5 % | 27.9 | +9.4 % | p = 0.07 |
| LightGBM (Optuna-tuned) | 22.8 ± 6.9 | +21.1 % | 30.0 | +2.7 % | p = 0.75 |
| LightGBM, level-adjusted target ¹ | 23.7 ± 7.7 | +18.2 % | **26.4** | **+14.5 %** | **p = 0.008** |
| MLP (PyTorch) | 23.5 ± 6.5 | +18.7 % | 40.3 | −30.7 % | significantly worse |
| Ensemble (0.55 LGBM / 0.15 Ridge / 0.30 MLP) | **22.3 ± 6.5** | **+22.9 %** | 31.1 | −0.9 % | p = 0.91 |

All CV improvements over the naive baseline are significant (Diebold-Mariano p < 0.001).
¹ This variant was added *after* the holdout diagnosis below, so its holdout score is not a clean test. By the
pre-set rule (choose on CV), plain LightGBM stays the production model.

**Honest conclusion.** Across two years of walk-forward CV the models beat the naive baseline by 16–23 % and
the gain is statistically significant. On the 3-month holdout they barely do. The reason is clear in the data:
in October 2026 the average price jumped to €232/MWh, above almost anything in training (Aug–Oct averages
143 → 166 → 232). LightGBM under-forecast October by €29/MWh on average, because trees cannot extrapolate
beyond the target range they have seen. Ridge extrapolates and holds up better. A model of the deviation from
yesterday's level (`LevelAdjusted`) fixes most of the gap, but it is slightly worse in the calmer CV period.
The missing driver is the fuel and CO₂ price level, plus outages and interconnector capacity; none of these
are in the data. The neural net matches LightGBM on CV but degrades badly out of regime, and the ensemble
inherits that. The next-day forecast for 2026-11-02 (mean €278) also landed €40 below the published price
(mean €318).

Other ML results:
* **Optuna** (50 TPE trials, last 4 CV months): CV MAE improved from 19.62 to 19.09.
* **Ablation** (drop one group, last 12 CV months): calendar +2.23, price lags +1.28, weather +0.63,
  neighbours +0.18, system forecasts +0.14, flows −0.11 (flows add nothing).
* **SHAP:** the main drivers are yesterday's same-hour price, then RO and HU prices of D-1, the same-weekday
  price, day of week, and residual load. The partial dependence on residual load rises monotonically. The
  drivers match market logic, and no same-day actual quantity is used, so there is no sign of leakage.
* **Quantiles (10/50/90) and conformal recalibration** (`src/calibrate.py`): the raw 10–90 % band covered only
  62 % of CV outcomes (target 80 %). Widening each side by the 90 % conformal quantile of its recent out-of-sample
  misses (only days up to D-2 are used; the window length is chosen on CV months only, 180 days) lifts CV coverage
  to **80.0 %** at the price of a wider band (mean width €44 → €63). On the holdout coverage rises from 48 % to
  **68 %** but still falls short: the October-2026 surge put 28 % of outcomes above the band (only 4 % below), so
  a calibration built from calmer months cannot fully absorb a regime shift. Shorter windows adapt faster (30 days:
  75 % on the holdout) but I did not switch after seeing the holdout. `predict_next_day` applies the calibrated band.
* **Spike classifier** (threshold chosen at cost FN = 5 × FP on CV months): the fixed-EUR definition (price above
  the training P95) stops working after the level shift: it is exceeded in 43 % of holdout hours. The
  **level-relative definition** (price above yesterday's daily mean by more than the training-P95 excess, €87 now)
  keeps the event rate at 7.7 % on the holdout: CV PR-AUC 0.61 vs a 6.5 % base rate, holdout PR-AUC 0.53 vs 7.7 %
  (about 7× lift) with precision 0.38 and recall 0.66. The live forecast uses this definition, so tomorrow's spike
  probability is meaningful (2–12 % per hour) instead of 100 % in every hour. **Cheap-hour classifier** (price below €5, about ten times
  more events than strictly negative prices and the event a battery cares about): CV PR-AUC 0.75 vs a 5.5 % base rate, holdout
  PR-AUC 0.50 vs 2.1 % (about 24× lift) with recall 0.94 and precision 0.38. **Negative-price classifier:** CV
  PR-AUC 0.56 vs a 1.9 % base rate; only 8 negative hours on the holdout, so that result is not informative.

<details>
<summary><b>Fuel and carbon prices: do they help?</b> (tested twice, adoption rule not met)</summary>

Code: `src/fuels.py`, `src/experiments/fuel_experiment.py`.

ENTSO-E carries no fuel or carbon prices, and the autumn-2026 surge (TTF about €104/MWh, up from €71 at the end of
September; Brent about $118) is exactly what the models missed, so this was tested properly, twice.

* **Sources:** daily TTF from OilPriceAPI (free tier, key in `.env`), daily Brent and a carbon ETC proxy from
  Yahoo Finance, EU gas monthly from the World Bank Pink Sheet. The vendor's daily TTF matches the World Bank monthly
  means within about 1 % (correlation 1.0 over 11 months). The free tier only returns the latest 500 days
  (from 2025-05-07), so each refresh is merged into a local cache and the history keeps growing; before May 2025
  the TTF level falls back to the monthly gas value.
* **No leakage by construction:** daily averages are used from D-2 only; a Pink Sheet month only from day 5 of
  the following month. `tests/test_fuels.py` checks that changing any later price never changes a feature
  (`python -m pytest tests`, 5 tests).
* **Adoption rule fixed in advance:** the group enters the production model only if it lowers LightGBM CV MAE on the
  last 12 CV months. It did not, so it is **off** in the headline model.
* **Fixed set of encodings, CV months only** (`reports/fuel_experiment.csv`; MAE in EUR/MWh, 12 CV months):

| Fuel features | LightGBM | Level-adjusted LightGBM |
|---|---|---|
| none | **20.13** | 20.68 |
| monthly gas + Brent + carbon (8) | 20.38 | 20.84 |
| levels only | 20.47 | 20.91 |
| scale-free changes only | 20.22 | 20.68 |
| daily Brent + carbon | 20.36 | 20.65 |
| monthly gas only | 20.43 | 20.90 |
| **daily TTF (3 features)** | 20.70 | 20.97 |
| daily TTF, scale-free (2) | 20.58 | 20.87 |
| daily TTF + Brent + carbon | 20.39 | 20.77 |
| all 11 fuel features | 20.60 | 21.00 |

No encoding beats "none"; the best alternative is −0.03 (noise) and daily TTF is worse by 0.2–0.6.
* **Why:** (1) yesterday's price and the neighbours' prices already carry the fuel level (daily TTF correlates 0.65
  with BG power in levels, but that information is already in the price lags); (2) the model's errors do correlate
  with the TTF level (+0.34 on 457 days: it under-forecasts when gas is high), but that is the regime problem again.
  There is only one high-gas episode in 16 months of daily history, and tree models cannot extrapolate to it;
  (3) the daily history is short, so most of the training rows only see the monthly proxy.
* **What would change this:** about a year more of daily TTF (the cache grows daily via the GitHub Action),
  or a paid tier with history back to 2023, plus a simple error-correction model on the TTF level. This is
  worth re-testing then, with the same rule.
* The with-fuels model still runs on the walk-forward and the holdout (`lightgbm_fuels` in the model table),
  so the comparison is visible: with all 11 fuel features CV MAE is 23.11 vs 22.84 and holdout MAE 31.80 vs 30.02
  (worse on both).

![MLflow comparison](reports/figures/mlflow_comparison.png)

*Generated from the MLflow tracking store (`src/tracking.py`). Run `mlflow ui --backend-store-uri
sqlite:///mlflow.db` for the interactive comparison page.*

</details>

<details>
<summary><b>Confidence intervals and the October problem</b> (regime robustness, bootstrap intervals)</summary>

Code: `src/robust_experiment.py`.

**Skill with 95 % intervals** (moving-block bootstrap over delivery days, blocks of 7 days, 2,000 resamples):

| Model | CV skill vs naive | Holdout skill vs naive |
|---|---|---|
| Ridge | +16.5 % [13, 19] | +9.4 % [0, 20] |
| LightGBM | +21.1 % [17, 24] | +2.7 % [−10, 19] |
| Ensemble | +22.9 % [19, 26] | −1.0 % [−14, 15] |
| LightGBM, level-adjusted | +18.2 % [14, 22] | +14.4 % [4, 25] |
| 50/50 blend (LightGBM + level-adjusted) | +20.8 % [17, 24] | +14.1 % [4, 25] |

On the holdout only the level-anchored models and Ridge exclude zero.

**The October problem.** Trees cannot extrapolate beyond the target range they were trained on; in October 2026 the average
price reached €232/MWh. Candidates were fixed in advance: baseline, level-adjusted (target = price − yesterday's mean),
recency-weighted (half-life 90 days), Ridge + tree on the residual, a 50/50 blend, a "guarded" switch (level-adjusted only when
yesterday's mean exceeds the training P98), and, added after seeing the first results (so it adds to the multiplicity),
a level/shape split (linear daily level + LightGBM on the hourly shape). **Rule, fixed in advance:** a variant replaces the
baseline only if its CV MAE is ≥ 0.1 lower *and* Diebold-Mariano gives p < 0.05 on the CV months.

| Variant | CV MAE | Holdout MAE |
|---|---|---|
| LightGBM (baseline) | **22.84** | 30.02 |
| level-adjusted | 23.68 | 26.39 |
| 50/50 blend | 22.93 | 26.50 |
| guarded switch | 23.23 | 27.31 |
| level + shape | 24.08 | 26.56 |
| Ridge + tree | 23.29 | 27.81 |
| recency-weighted | 23.40 | 34.92 |

**No variant meets the rule, so the baseline stays the headline model.** The pattern is consistent: level-anchored variants
lose a little on CV and gain about 3.5 MAE in the October episode; in the 8 earlier "level-shift" months (price moved ≥ 25 %
versus the previous three months, `reports/robust_episodes.csv`) they mostly did not help. They are cheap insurance against
extrapolation, not a tested improvement; recency weighting is clearly worse on the holdout. The next-day forecast therefore
also shows the level-adjusted cross-check and the blend, and the Trader Brief warns when they disagree by more than 10 %. On the
one day I could check against published prices after the fact (3 Nov 2026, not a clean live test) the main model had MAE 16.5,
the blend 17.6 and the level-adjusted model 28.2.

The Diebold-Mariano test was checked by Monte Carlo (`tests/test_evaluate.py`): for equally accurate models it rejects at the
5 % level 5.5–7 % of the time, i.e. it is mildly liberal. The headline CV tests have p-values far below that margin;
borderline holdout results (p = 0.07–0.1) should be read with that in mind.

</details>

<details>
<summary><b>Interconnector capacity and plant outages</b> (why neither is a feature)</summary>

Code: `src/outages.py`, `src/outage_experiment.py`.

* **Day-ahead interconnector capacities (NTC)** for RO ↔ BG and GR ↔ BG are published before the auction and are complete
  (6 features, `capacity` group). They are informative in isolation (the average |BG − RO| gap is €5.3 when import capacity is in its
  lowest 20 % against €2.6 otherwise) but **did not pass the adoption rule**: CV MAE 20.54 with vs 20.13 without
  (last 12 CV months, greedy rule in `run_all.decide_optional_groups`). Price lags already carry most of this.
* **Plant outages (REMIT).** The ENTSO-E API returns only the *latest revision* of every outage document (849 documents,
  up to 48 revisions each), so what was known at gate closure on a past day **cannot be reconstructed**: a "published before
  gate closure" filter undercounts old days (for one 60-day window it sees 11 MW of lignite outages against 136 MW in the final
  documents), and ignoring publication time would leak the future. So outages are **not a model feature**. As an upper bound,
  perfect (leaky) knowledge of the final outage windows changes CV MAE by +0.04 (20.17 vs 20.13), and the strict, leak-free
  version by −0.04: **even perfect outage knowledge does not help**. `predict_next_day` still records a point-in-time outage
  snapshot to `reports/outage_pit.csv` each run, so a clean history accumulates if it is ever worth revisiting.
* **Re-test (2026-11-03, `src/retest_optional.py`).** A probe on a fully past month (April 2026) still returns exactly one revision per
  document (22 documents, none with several), and only 1 of the 180 point-in-time snapshot days needed exist, so outages remain
  untestable without leakage. Capacity and fuels were re-run on the current data under the same rule: CV MAE 20.53 with capacity and
  20.60 with fuels against 20.13 without either, so neither is adopted. The script runs weekly in the forecast workflow, writes
  `reports/retest_status.json`, shows the result on the About page, and re-runs the outage experiment automatically the day either
  precondition is met.

</details>

<details>
<summary><b>Weather uncertainty</b> (notebook 04b)</summary>

| Setup (same LightGBM, 2024-07 to 2026-10) | Price MAE |
|---|---|
| Oracle: observed weather of day D | 23.69 |
| Realistic: Open-Meteo forecast issued D-1 | 23.62 |
| No weather features | 24.17 |

Weather features are worth about €0.55/MWh of MAE. The oracle is no better than the realistic D-1 forecast,
and injecting 0.5–2× the measured weather-forecast error leaves price MAE at 24.5–24.7. Two findings explain
this:
1. The ENTSO-E solar forecast error is large (MAE 241 MW, 37 % of mean output, rising to about 440 MW in
   2026) but essentially uncorrelated with the point-weather error (R² ≈ 0). That points to capacity growth
   and curtailment, not weather.
2. The residual-load forecast miss has no relationship with the day-ahead price error. That is market logic:
   the day-ahead price clears on D-1 forecasts, so realised misses move intraday and imbalance prices instead.
   Weather risk is therefore an intraday and balancing exposure.

</details>

### Battery value (notebook 05)

1 MW / 2 MWh, 90 % round-trip efficiency, one cycle per day, settled at actual day-ahead prices over 853 days:

| Schedule | EUR per MW-year | % of perfect foresight |
|---|---|---|
| Perfect foresight | 113,700 | 100 % |
| Production forecast (adaptive ensemble) | 101,500 | 89 % |
| Static blend (LightGBM, Ridge, MLP) | 101,100 | 89 % |
| LightGBM forecast (previous model) | 100,000 | 88 % |
| Naive (yesterday's prices) | 94,900 | 83 % |

The production forecast is worth about **€6,600 per MW-year** over the naive rule. Sensitivity at 90 % efficiency, LightGBM
schedule: 1 h → 61k (forecast captures 86 %), 4 h → 194k (92 %). Revenue is driven by the daily spread: average daily
revenue is €134 in the lowest spread quartile and €542 in the highest.

**Monte Carlo revenue risk** (`src/montecarlo.py`, dashboard *Battery Simulation*): the battery schedule is fixed by the forecast; the
uncertainty is the price it settles at. Scenario revenue is the revenue expected at forecast prices plus a "slippage" (realised minus
expected revenue of a past day's own schedule) drawn from the last 180 days. A simpler generator that adds independent error vectors
to the forecast was tested too and rejected on the CV months: it covered only 72% of days in its P10-P90 range, because realised revenue falls
systematically short of the revenue expected at forecast prices (the optimiser's curse: the schedule sells where the forecast is too high).
Calibration back-test (each day uses only earlier errors): the P10-P90 range holds **83%** of CV days (target 80%) and
**70%** of holdout days, so it is too narrow in the autumn-2026 regime shift. Scenario years (7-day blocks) give a median of
EUR 82k per MW-year, P5-P95 EUR 74k-91k. Daily loss probability is conservative (4% predicted vs
0.6% realised). It is a scenario analysis conditional on recent errors, not a structural price model.

**Costs, risk filter and project view** (`src/battery_study.py`, dashboard *Battery Simulation*):

* **Degradation:** every €5/MWh of wear cost on throughput removes about €3.6k per MW-year; at €15/MWh the LightGBM schedule earns
  €89k instead of €100k (naive €84k, perfect foresight €103k). The forecast keeps its roughly €5.5k advantage over naive.
* **Confidence filter** (stay idle when the expected daily profit is below a threshold, chosen on CV months only): it adds nothing.
  Bulgarian daily spreads always cover the round-trip losses, so the best threshold on CV is €0 (trade every day).
* **Investment view:** payback, IRR, NPV and break-even capex from the back-tested net revenue, with capex, opex, lifetime and
  discount rate as sliders. All inputs are assumptions, not quotes; the robust number is the **break-even capex** (NPV = 0), which
  needs no capex assumption. It is based on 2023–2026 day-ahead arbitrage alone, a back-test, not a promise.
* **Balancing reserve capacity (indicative):** ENTSO-E publishes contracted reserve prices for Bulgaria. They are **constant for long
  stretches** (e.g. FCR €10 → €50 → €25/MW/h), which points to administered rather than competitively cleared prices, and the markets
  are tiny (FCR about 29 MW and aFRR-up about 110 MW contracted over the last 12 months). At the latest prices the capacity payment
  would be around €240k per MW-year for FCR/aFRR-up if fully awarded (about €47k for aFRR-down/mFRR-up), but a single battery is a large
  share of those markets and a small fleet saturates them, so the price-taker assumption fails. Activation, state-of-charge management
  and prequalification are ignored. The dashboard shows it separately with an "awarded and available" haircut slider.

See `MODEL_CARD.md` for intended use, evaluation summary and known failure modes.


## Dashboard details

**Navigation and home.** One fixed header carries the brand, five primary page links (current page highlighted), an **All pages**
menu that lists every page (two columns, always reachable even on a phone, where the header shows the current page and the menu) and a
*Settings* menu (theme, language, data status, sign-out). Theme and language are kept in plain session keys, so they survive page switches.
The default page is **Home**: what the project is, three numbers computed from the reports, a card for every page, how it works, and what
makes it honest.

**Design and accessibility** (`app/theme.py`, `app/style.css`): one design system for all pages. Chart colours are a fixed-order
categorical palette checked with a colour-blind (CVD) separation and contrast validator; emphasis is one accent against neutral
marks, thin marks, direct labels plus a legend, and no dual axes. Page titles and chart titles that state a finding are computed
from the data, not typed in. Filters sit in one bar above the content they scope. Every chart has a *Table view* with CSV download and
a screen-reader description; text meets WCAG AA contrast, focus is visible, touch targets are 44 px on small screens, motion stops when the
browser asks for reduced motion, and the layout reflows down to phone width. The headless smoke test renders every page.

**Light and dark theme, English and Bulgarian.** *Settings* switches both; they are also in the URL (`?theme=light&lang=bg`), so a link opens
exactly that view, and the browser language picks Bulgarian by default. Dark and light are two separately selected palettes (the light one was
run through the same CVD and contrast validator), not an automatic flip, and colours are resolved per session so two visitors on different
themes never share state. The Bulgarian text lives in `app/i18n_bg.py`, keyed by the English source with computed numbers as placeholders;
anything without a translation falls back to English, and a test fails if a default page render contains untranslated sentences.

**Interactive extras.** The Overview opens with *Tomorrow around the clock*: the next-day forecast as a 24-hour dial and an hour ribbon
(every cell carries its number and a marker, never colour alone), with *Ask the market*, five plain questions whose answers are computed
from the forecast and light up the dial and ribbon. A month-by-month animation shows the solar dip deepening and fading. *Beat the Model*
is a small game: schedule a 1 MW / 2 MWh battery for a past day, then see it settled against LightGBM, the naive forecaster and perfect
foresight; the scoreboard warns that a handful of rounds proves nothing.

### Access

The app has a single user, so it relies on the host's access control: the repository is private and the Streamlit Community
Cloud app only opens for viewers its owner has invited (Streamlit's own sign-in). There is no watermark, copy block or blur.

The app's own password screen (`app/auth.py`) is **off by default**. To share the app more widely, switch it on in
`.streamlit/secrets.toml` (Streamlit Community Cloud: *App settings, Secrets*) with a hash from `python -m src.make_password_hash`:

```toml
[auth]
required = true
users = { alice = "pbkdf2_sha256$...", bob = "pbkdf2_sha256$..." }   # or: password = "pbkdf2_sha256$..." for one shared password
```

Once on, it fails closed (no credentials, nobody gets in), checks salted PBKDF2-SHA256 hashes with a constant-time comparison, locks
an account for every session after repeated failures (doubling up to 15 minutes), and signs sessions out after 30 minutes idle or
12 hours. `[protect] downloads = false` (or `EMA_PROTECT_DOWNLOADS=0`) hides the download buttons.

## Data

| Source | Dataset | Use |
|---|---|---|
| ENTSO-E | Day-ahead prices BG, RO, GR, HU | target, neighbour features, spreads |
| ENTSO-E | Actual total load | analysis, residual-load error |
| ENTSO-E | Day-ahead load forecast | feature (known before gate closure) |
| ENTSO-E | Day-ahead wind and solar forecast | training target of the weather-based estimate (published after gate closure, so not a live input) |
| ENTSO-E | Actual generation per type | analysis only (never a feature) |
| ENTSO-E | Physical flows BG ↔ RO, GR, RS, MK, TR | net position (D-2 feature, analysis) |
| Open-Meteo | Historical Weather API (observed / reanalysis) | ground truth, oracle experiment |
| Open-Meteo | Previous Runs API, day-1 run (forecast issued on D-1) | **only weather feature** |
| Open-Meteo | Historical Forecast API | proxy before the D-1 archive starts (flagged) |
| World Bank Pink Sheet | EU natural gas (monthly, USD → EUR with monthly EUR/USD) | fuel features, lagged by publication date |
| OilPriceAPI | Daily TTF gas (EUR/MWh), free tier = latest 500 days, merged into a growing cache | fuel features (D-2 average) |
| Yahoo Finance | Brent (`BZ=F`), carbon ETC proxy (`CO2.L`), EUR/USD, TTF front-month snapshot | fuel features (D-2 close), TTF log |
| `holidays` | Bulgarian public holidays and bridge days | calendar features |

Weather points: Sofia (demand), Dobrich (north-east wind cluster), Stara Zagora (Thracian solar cluster).
History: 2023-01-01 to the last complete day.

### Data traps and how they are handled

* **Time zones / DST:** everything is stored in UTC, so 23- and 25-hour local days need no special case.
  The display uses Europe/Sofia. The delivery day is defined in market time (CET).
* **15-minute MTU:** BG day-ahead prices switched from 60-minute to 15-minute resolution in October 2025
  (see `reports/resolution_by_month.csv`). All series are resampled to the hourly mean.
* **Gaps:** gaps of up to 3 hours are linearly interpolated. Longer gaps stay missing, and those hours are
  dropped from training. Counts per series are in `reports/data_quality.csv`.
* **ENTSO-E column format change:** generation per type switches from flat columns to
  `(type, Actual Aggregated / Consumption)` once storage reports consumption. The cleaning step merges both.
* **Negative and extreme prices** are kept and flagged (`is_negative`). They are never clipped.
* **Leakage:** actual load, generation and same-day flows are never used as features. Weather features are
  D-1 forecasts, never observed weather of the delivery day.

## Method

**Information set at gate closure (12:00 CET, D-1):** BG and neighbour prices up to D-1, the ENTSO-E D-1
load / wind / solar forecasts for D, D-1 weather forecasts, calendar, and net physical flows up to D-2.
Feature groups (`reports/feature_groups.json`): calendar (cyclic hour and month, holiday, bridge day),
price lags (24h, 48h, 168h, same weekday ×3, D-1 mean/std/min/max, 7-day mean/std), neighbours (D-1
prices and BG−X spreads), system forecasts (load, wind, solar, residual load, ratio, daily mean and
ramp), flows, and weather.

**Validation:** expanding-window walk-forward. Retrain each month and test on the next month (from 2024-07).
The **last 3 months are a final holdout**. Optuna tuning, ensemble weights and classifier thresholds use
only the earlier CV months.

**Models:** naive same hour yesterday, naive same hour last week, Ridge, LightGBM (Optuna-tuned), PyTorch
MLP, weighted ensemble, quantile LightGBM (10/50/90 %), and a LightGBM spike / negative-price classifier.

**Metrics:** MAE, RMSE, skill score = 1 − MAE / MAE(best naive), Diebold-Mariano test (daily-averaged
loss differentials, Newey-West variance), and mean ± sd across monthly folds. MAPE is not used because
prices cross zero. Quantile forecasts use pinball loss and coverage. Classifiers use PR-AUC, precision,
recall and a cost-based threshold.

## Repository

```
src/
  config.py            paths, zones, period, weather points, seed
  ingest.py            ENTSO-E + Open-Meteo download with monthly Parquet cache and retry
  clean.py             UTC hourly alignment, 15-min resampling, gap handling, data-quality report
  features.py          gate-closure-safe features
  models.py            naive, Ridge, LightGBM (+quantile, classifier), PyTorch MLP
  evaluate.py          walk-forward, metrics, Diebold-Mariano
  tune.py              Optuna with time-based CV
  ml_plus.py           NN, ensemble, quantiles, classifier, SHAP, ablation, drift, weather study
  explain.py           SHAP plots and tables, partial dependence
  monitor.py           rolling MAE, PSI, retraining rule
  weather_study.py     forecast-vs-actual weather, oracle / realistic / no-weather, noise injection
  battery.py           daily LP arbitrage, settled at actual prices
  calibrate.py         conformal recalibration of the quantile band (leak-free)
  validate.py          data validation that stops the pipeline on broken inputs
  robust_experiment.py regime-robust variants, bootstrap intervals, level-shift episodes (pre-set rule)
  outages.py           plant-outage documents: leak-free limits, upper-bound frames, point-in-time recorder
  outage_experiment.py value of outage knowledge (CV only)
  retest_optional.py   weekly check of the preconditions for testing outages; re-tests capacity/fuels on demand
  reserve.py           balancing reserve prices and volumes for BG
  battery_study.py     degradation, confidence filter, reserve stacking
  montecarlo.py        Monte Carlo revenue scenarios (error-vector vs slippage generators) and calibration back-test
  track_record.py      live forecast log and scoring (pre-gate-closure runs only)
  fuels.py             lag-safe fuel & carbon features (no leakage by construction)
  fuel_experiment.py   do fuel prices help? fixed encodings, CV only
  predict_next_day.py  next delivery-day forecast file
  build_notebooks.py   generates and executes notebooks/
  run_all.py           one command end to end
  ensemble.py          production point forecast: adaptive ensemble of four members, LEAR, member log and weights
  phase1_experiment.py candidates vs the previous model under a pre-set rule (weekly refit, asinh, LEAR, ensembles, adaptive band)
  regional_experiment.py  German prices and neighbours' forecasts: tested, held back
  battery_uncertainty.py  bias-corrected battery scheduling: tested, rejected
  quarter_hour.py      15-minute forecasts: within-hour shape on top of the hourly forecast (experiment + production)
  battery_quarter.py   battery value with 15-minute products (quarter vs hourly scheduling, pre-set rule)
  live_scores.py       live scores of each ensemble member and of the 15-minute forecast
  serving.py           builds every JSON payload from reports/ (forecast, track record, metrics, market, battery plan, status)
  export_api.py        writes the payloads to reports/api/v1/ for static hosting
api/                   FastAPI service over the same payloads (optional API key; refuses to start open in hosted mode)
web/                   Next.js front end: Tomorrow, Battery, Track record, Market, Model (English/Bulgarian, dark/light, sign-in gate)
app/                   Streamlit dashboard: dashboard.py (router), home.py, overview.py, views/ (9 pages), auth.py (optional sign-in, off by default), theme.py (header, palettes), style.css + style_light.css, i18n.py + i18n_bg.py (English/Bulgarian), signature.py (market clock, ribbon, Ask the market)
notebooks/             01 data quality · 02 insights · 03 forecasting · 04 ML deep dive · 04b weather · 05 battery
reports/               all results the dashboard reads (CSV / Parquet / figures)
tests/                 leakage, evaluation maths, walk-forward, battery, Monte Carlo, validation, translation and palette checks, dashboard smoke (every page in English/dark and Bulgarian/light)
.github/workflows/     ci.yml (tests on every push) and next_day_forecast.yml (daily forecast, stretch)
Makefile, Dockerfile   one-command targets; dashboard-only container
```

## Live track record and tests

* **Live track record** (`src/track_record.py`): every run of `python -m src.predict_next_day` is appended to
  `reports/forecast_log.csv` with its generation time. A forecast counts as *live* only if it was generated before
  gate closure (12:00 CET on D-1), and the first live forecast of an hour is never overwritten. Live forecasts are
  scored against the published day-ahead price and the naive baseline in `reports/live_track_record.csv`, shown on the
  Forecast page. The daily GitHub Action publishes both files, so this fills in from the first scheduled run.
* **Tests** (`python -m pytest tests`, 292 tests, also verified in a brand-new environment built from `requirements.txt`):
  the whole feature builder is checked for leakage (changing any price on the delivery day or later, or any flow from D-1 on,
  must leave every feature of that day unchanged, plus a sanity test that yesterday's prices *do* change the lag features), the
  fuel and outage features are checked the same way, the evaluation maths (Diebold-Mariano size by Monte Carlo, pinball loss,
  bootstrap intervals) and walk-forward splits (never train on the test month) are tested, the battery optimiser respects its
  physical constraints (power, capacity, cycles, efficiency, degradation, investment arithmetic), the data validation rules
  fire, and a headless smoke test runs **every dashboard page** against the committed reports.
* **Data validation** (`src/validate.py`): the pipeline stops on a broken schema, duplicate or irregular timestamps, prices outside the
  harmonised range, low coverage or a stuck feed, and warns on stale data (`reports/data_validation.csv`).
* **CI** (`.github/workflows/ci.yml`) runs the tests and the dashboard smoke test on every push. `Makefile` and `Dockerfile`
  give one-command setup, pipeline and a dashboard-only container.

## Deploying the dashboard

The dashboard only reads the committed files in `reports/`, so it can be hosted without the data or the models.
On Streamlit Community Cloud point the app at `app/dashboard.py`; the lightweight `app/requirements.txt` (no torch,
MLflow or SHAP) is picked up automatically. `requirements-lock.txt` pins the exact versions the project was tested with; `scripts/update_lock.sh` rebuilds it with a
resolver (see `docs/ops/quality.md`).

## Monitoring and retraining rule

Retrain monthly on the expanding window. Retrain immediately if the rolling 30-day MAE stays more than
**20 % above its CV level for 14 consecutive days**, or if a key feature (load, wind, solar or
residual-load forecast, D-1 prices) shows **PSI > 0.25** against the training reference.

In the back-test the rule would have fired on 101 days, in three episodes: summer 2024 (33 days),
the winter 2024/25 price peak (46) and the October-2026 surge (21, where D-1 price features also show
PSI > 2). PSI on load and solar partly reflects seasonal mix (the
reference is whole years), so read the month-by-month PSI heatmap in the Model Lab against the same months of
earlier years.

## Limitations

* Daily TTF history is only 16 months deep (free tier); no hydro reservoir levels. Brent, a carbon proxy, monthly and daily gas,
  interconnector capacities and (as an upper bound) plant outages were tested and did not help (see above). Outages cannot be
  used point-in-time from the API history.
* The headline model under-forecasts when the price level leaves the training range; the level-anchored variants help in the
  October-2026 episode but not in earlier level shifts, and no variant passed the pre-set rule.
* Forecasts are hourly (15-minute products are averaged); a quarter-hour model was not built.
* ENTSO-E's day-ahead wind/solar forecast for Bulgaria is published after gate closure (it was missing on every live run,
  Nov-Dec 2026). Until 5 December 2026 the back-test assumed it anyway, which made it €3.42/MWh too optimistic for the
  model that ran. Production now uses an estimate from the D-1 weather forecast instead (see December 2026 above). The
  load forecast must be published before the run: without it the CV MAE is €2.56 worse, so the run should start after
  about 08:50 UTC in winter. The replay treats D-1's last CET hour as complete, although live its wind/solar comes a day later.
* The archived D-1 weather forecast exists only from February 2024. Earlier hours use a stitched
  short-lead forecast, flagged in `weather_fc_is_proxy` and excluded from the weather experiments.
* Calibrated bands still under-cover in a regime shift (68 % on the holdout, target 80 %); the live track record
  (below) will show how they behave out of sample.
* The battery base case is day-ahead arbitrage, price-taker, without network charges, taxes or intraday revenue. Degradation is a
  configurable cost; reserve capacity revenue is indicative only (administered prices, tiny markets).


## Contributing and feedback

Issues and pull requests are welcome. Before opening a PR, run `python -m pytest tests` (the dashboard smoke test renders every page in
English/dark and Bulgarian/light). For a change that touches modelling, say what the pre-set adoption rule is and what the CV months show.

## License and acknowledgements

Code is released under the [MIT License](LICENSE). Market data comes from the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)
and [Open-Meteo](https://open-meteo.com/); fuel context from the World Bank Pink Sheet, OilPriceAPI and Yahoo Finance. Check each provider's
terms before republishing raw data. This is research and education, **not trading or investment advice**.
