# A7: what grows the repository, measured (10 Dec 2026)

Item A7 in the improvement plan assumed that the **daily logs** grow the repository. The measurements below show that this is wrong.
The **Monday retrain** grows it, because it re-commits the whole back-test every week. This note gives the numbers and two small
changes that would stop the growth. The owner approved all three proposed changes on 10 Dec; they are implemented as described under "Done" at the end.

## How it was measured

- **Clone size.** `main` was cloned with `git clone --bare --no-local` and packed with `git gc --aggressive`. This is close to what
  GitHub serves on a clone. The working copy's `.git` (81 MB) overstates the size, because about 49 MB of it is loose, unpacked
  objects.
- **Per-file cost.** The cost of each file's history is the packed size of all its versions (`git cat-file --batch-check`,
  `%(objectsize:disk)`).
- **Format comparisons.** Two consecutive real versions of a file were committed into a scratch repository, which was then packed.
  The extra pack size from the second version is what one more retrain costs in that format.

## Findings

**1. A fresh clone of `main` is 34 MB.** The history grew 22 MB between 15 Nov and 10 Dec. At that rate (about 0.9 MB a day,
roughly 320 MB a year), the repository passes the 500 MB limit in about 18 months.

**2. The Monday retrain causes almost all of the growth.** The workflow runs `git add -f reports` on Mondays, which re-commits
every report:

| Added between 15 Nov and 10 Dec | MB (packed) | Committed by |
|---|---|---|
| `reports/predictions.csv` (the walk-forward back-test, about 10 MB per version, 30 columns at 17 significant digits) | 11.4 | Monday retrain |
| `reports/market_hourly.parquet` | 3.6 | Monday retrain |
| Weekly samples and figures (SHAP values and plots, weather and error samples, Monte Carlo calibration) | about 4 | Monday retrain |
| Daily logs (band scores, member log, run log, API JSON, 15-minute forecast) | about 0.6 (about 20 KB a day) | every daily run |
| Code and docs | 1.1 | people |

Moving the daily logs to a release asset, as A7 proposed, would save about 7 MB a year. It would also add a loader and a second
place where data lives. **This note recommends dropping that version of A7.**

**3. Each back-test version costs as much as a new file**, because the numbers are written at full float precision. Cost per
retrain, measured on the real 30 Nov and 7 Dec versions:

| Format of `predictions.csv` | First version | Each later version |
|---|---|---|
| CSV as today | 3.9 MB | +4.1 MB |
| Parquet, zstd | 4.1 MB | +4.2 MB |
| CSV, rounded (prices to the cent, probabilities to 4 decimals) | 1.3 MB | +1.3 MB when every row changes |
| CSV, rounded, past months unchanged and a month appended | 1.3 MB | **+0.05 MB** |

`market_hourly.parquet` already packs well against its previous version: +0.04 MB for one more week. It needs no change, and
splitting it into one file per month did not help (+0.11 MB).

**4. With unchanged code, the back-test is mostly stable, but not always.** Each weekly version was compared with the one before:

- **23 → 30 Nov.** No model or feature code changed, and no past prediction moved by more than half a cent. Rounded, that week
  would have cost 0.05 MB instead of 4 MB.
- **16 → 23 Nov.** No model or feature code changed and the pinned dependencies were the same. Even so, LightGBM's predictions
  changed in 8 of 28 months. Each of those months changed completely (100% of its hours); the others did not change at all. The
  median change was €1.8/MWh and the 95th percentile €8/MWh. The MLP changed in 8 different months (median €0.2/MWh). Ridge did not
  change, which says the features were the same. LightGBM's cross-validation MAE (average absolute error on the test months) moved
  from 23.148 to 23.164 €/MWh.
- **What was ruled out on this machine (16 cores).** Three repeat runs, thread counts 1, 2, 4 and all cores (with and without
  `deterministic=True`), and forced row-wise against column-wise histograms all gave identical predictions.

The most likely remaining cause is the GitHub runner. `ubuntu-latest` does not always run on the same CPU type, and the training
may not give identical results on a different CPU. This was **not proven**: proving it would need workflow runs, which are the
owner's to start.

Why it matters:
- Its effect on ADR-0004 decisions is far below their margins: 0.016 €/MWh is 0.07% of the MAE.
- But a back-test that changes without a code change is a weak point for the "tested without peeking" claim.
- It also costs about 1 MB a week in git, even with rounding.

## Proposal (waiting for the owner)

| # | Change | Saves | Risk |
|---|---|---|---|
| A7a | Round the numbers in `predictions.csv` when it is written: prices to the cent, probabilities to 4 decimals. Do it in one helper used by every place that writes it (six calls in four modules). | 4.1 MB → 0.05–1.3 MB a week | Every stored number moves by at most half a cent (or 0.00005 for probabilities). Steps that read the file back see the rounded values, which moves an MAE by less than 0.005 €/MWh. |
| A7b | The scheduled Monday retrain commits a fixed list of reports instead of `git add -f reports`. Figures and samples are committed only on a manual retrain (`inputs.retrain`) or when model code changed. | about 1 MB a week | Medium: a report missing from the list goes stale on the dashboard. A test can check that the list covers every file the dashboard reads. |
| A7c | The Monday retrain writes one line to the run log: the largest change in any past month's back-test predictions, and how many months changed. | Nothing in size. It shows when the back-test drifts without a code change. | Low |
| — | The daily logs stay in git. | — | — |

With A7a and A7b, the growth falls from about 4 MB a week to 0.1–1.5 MB a week, depending on how often the code changes. That is
about 5–75 MB a year instead of about 200 MB (the retrain's share of today's 320 MB a year). The 500 MB rule (B1) then stays years away, without a second storage place.
A7c is what would settle finding 4.

Not proposed: rewriting history to delete old back-test versions. It is destructive, needs a force-push, and breaks every clone.
At this rate of growth there is no need for it.

## Done (10 Dec 2026, owner's go-ahead)

- **A7a.** `src/predictions_io.py` writes the back-test with prices to the cent and probabilities to 4 decimals. All six places
  that wrote `reports/predictions.csv` use it, and a test stops a new one from writing around it. Real file: 9.6 MB → 4.3 MB.
- **A7b, changed from the proposal.** A fixed list of files to commit would let a new report go stale without anyone noticing. The
  workflow instead still adds all of `reports/` on a retrain, then holds back the figures and samples outside the first week of
  each month: `reports/figures`, `reports/*_sample.csv`, `reports/res_error_vs_price_error.csv`. A new report is therefore always
  published. A held figure or sample is at most a month old.
- **A7c.** `src/backtest_drift.py` runs after each retrain. It saves the old back-test before the retrain and compares the new one
  with it. One row per retrain goes to `reports/backtest_drift.csv`: months moved per model, largest and median change,
  LightGBM's CV MAE before and after, the runner's CPU, and whether `src/` or the dependency lock changed since the old back-test
  was published. The same line goes to the job summary. It is report only and never stops a run. Run on the 16 and 23 Nov
  versions it gives the numbers above: LightGBM moved in 8 of 28 months, Ridge in none.
