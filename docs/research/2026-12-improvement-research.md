# How the BG day-ahead forecast can be improved: diagnosis and research (9 December 2026)

This is an improvement plan for the forecast. Every model change below should still go through the project's process: a
pre-registered rule on the walk-forward CV months, or a prospective shadow test. Nothing here is adopted.

**Status, 9 December 2026:** idea 1 (pooled regional model) was tested and did not pass its CV rule
(`docs/experiments/2026-12-pooled-regional.md`: CV −€0.26/MWh, p 0.24 after Holm, surge hours +€1.43). Idea 7 is in
place as `docs/adr/0004-evaluation-protocol.md` (live band scores, shadow-first decisions with a Holm correction).

## 1. What the live data says (28 live days, 7 Nov to 9 Dec, 672 hours)

| Measure | Value |
|---|---|
| Live MAE | €55.4 vs naive €64.0 (about 13 % better on these hours; the alarm's hour-weighted figure is +18.5 %) |
| Mean bias (actual − forecast) | +€13.0, but this mixes two opposite failure modes (below) |
| Actual above the band (above p90) | 13.2 % of hours (target 10 %) |
| Actual below the band (below p10) | **22.6 %** of hours (target 10 %), so the band is too high more often than too low |
| Worst hour block | 10:00–20:00, MAE about €70; nights about €32, but 27 % of night hours fall below the band |
| Live battery value | 52 % of perfect foresight (back-test 89 %) |

**Failure mode 1: surges are missed (the expensive one).** On 1, 3 and 7 Dec the forecast was too low by €106, €226 and
€185 on average. Those three days account for about a third of all live absolute error. Daily error correlates 0.54 with
the day-on-day price jump, so the model is late to regime changes.

**Failure mode 2: the forecast stays too high on calm or falling days.** On 13, 15, 16, 18, 20 and 23 Nov the bias was
−€40 to −€76. The lag features anchor the forecast to recent high prices.

**Key structural fact: Bulgaria's price is a regional price.** BG clears at almost exactly the Romanian and usually the
Hungarian price:

| Day | BG | RO | HU | GR |
|---|---|---|---|---|
| 2 Dec | 314 | 316 | 319 | 232 |
| 3 Dec | **478** | 525 | **560** | 281 |
| 7 Dec | **455** | 458 | 457 | 322 |

The surges are SEE/CEE coupling events, set at the border with Hungary/Core, not Bulgarian events. ACER found that
the 2024 SEE price spikes were driven mainly by a lack of flexible evening supply to replace solar, with HU, RO, BG and GR
highest. REKK found that a small number of critical network elements cause most regional price peaks.

## 2. What has already been tested (don't repeat it)

The following were pre-registered and **did not pass** on CV, or are running as shadows until about February 2027:
- **Surge inputs:** neighbour stress and momentum, the D-2 generation mix, hydro reservoirs.
- **Level and regime variants:** 7 regime variants plus level corrections.
- **Surge-focused training:** recency weights, and a two-step surge blend (now the `mix` shadow).
- **Surge recalibration:** isotonic and tail layers.
- **Feature groups:** fuels (gas/coal/carbon), cross-border capacity, ENTSOG gas flows (now the `gas_lgbm` shadow).
- **Bulgarian plant outages:** even perfect (leaky) knowledge of the final outage windows changed CV MAE by +0.04, and a
  leak-free history can't be rebuilt, because the API serves only the latest revision. Point-in-time snapshots are logged
  daily to `reports/outage_pit.csv`.
- **German prices plus neighbours' RES/load forecasts:** helped in normal months but hurt badly during the surge, so they
  are held back (README).
- **Band variants:** faster ACI, shorter window, volatility-scaled scores. ADR-0002 concluded that no band built from past
  errors reaches surges, so the gap is in the point forecast.

## 3. Ranked improvement ideas

| # | Idea | Targets | Effort | Expected value |
|---|---|---|---|---|
| 1 | Pooled regional model (BG + RO + HU) | surges, level shifts | M | **High** |
| 2 | Regional (RO/HU/GR) outages, shadow-only | surges | M | Low–medium |
| 3 | Hourly evening-ramp features for the wider region | evening surges | S–M | Medium (earlier regional inputs hurt in the surge) |
| 4 | Online aggregation (BOA / CRPS learning) instead of 1/MAE² weights | everything, band | S | Medium |
| 5 | Hour- and side-conditional conformal band | band under-coverage | S | Medium (calibration only) |
| 6 | Foundation-model member (Chronos-2 / TabPFN-TS with covariates) | diversity | S–M | Uncertain |
| 7 | Evaluation upgrade: run every candidate in shadow, Holm-corrected | process | S | High (decision quality) |

### 1. Pooled regional model (highest-value idea not yet tried)
- **What:** train each ensemble member on stacked rows from **BG, RO and HU** (optionally SK and CZ), with a zone indicator
  and zone-specific features. Then predict BG, or predict the regional (HU/RO) price plus a learned BG spread.
- **Why it should help:**
  - The three prices are equal in most hours, so the target behaviour is shared.
  - Pooling roughly triples the number of training rows, and the surge rows especially, which is the scarcest part of the data.
  - HU sits next to the Core region, where surges start.
  - Recent work points the same way: multi-zone and cross-market models with cross-border covariates (graph models across
    European zones, cross-market meta-learning, a pan-European zone benchmark).
- **Data:** ENTSO-E day-ahead prices, load and RES forecasts for RO and HU (already partly ingested as `reg_*` features). Free.
- **Test:** pre-register, judged on CV surge-hour MAE plus overall MAE (the ADR-0002 rule), and also enter it as a shadow.

### 2. Regional outages, tested prospectively only
- **What:** planned and forced outages announced **before gate closure** for delivery day D: MW unavailable by fuel type for
  BG, RO, HU, GR and RS. Big units matter most: Kozloduy, Cernavodă, Paks, and the lignite fleets.
- **Already tried for Bulgaria alone, without effect** (see section 2). The untested part is **regional** outages (Cernavodă,
  Paks, RO/HU lignite), since the price is set regionally.
- **Why it's different from the failed `genmix` test:** that test used actual D-2 generation, which reflects the past. Outage
  notices describe day D. ENTSO-E's own analysis says eastern European price peaks are supply-driven, and that small changes
  in the supply margin cause strong price reactions.
- **Caveats:** outage data quality is mixed, with inconsistent planned/forced labels and duplicates. Build an as-of
  (point-in-time) ingest so that only notices published before 12:00 CET on D-1 are used.
  Past days can't be reconstructed leak-free, so the only honest test is prospective: extend the existing BG snapshot
  (`reports/outage_pit.csv`) to RO/HU/GR now, and judge it as a shadow after enough days. Low priority.

### 3. Hourly evening-ramp features for the coupled region
- **What:** for each hour of D, regional residual load (load − wind − solar) summed over HU + RO + BG + GR (+ RS, SK), and
  the **evening ramp**: residual load at 17–20h minus at 11–14h.
- **Risk:** the existing regional forecast features helped in normal months but hurt during the surge and are held back.
  A ramp feature may behave the same way, so test it inside the pooled model (idea 1) and in shadow.
- **Why:** ACER attributes SEE spikes to evening flexibility shortage after solar drops. The current model has daily RES
  aggregates (`res_load_d_ramp`) and per-zone forecasts, but no regional hourly ramp. Live errors peak at 10–20h.

### 4. Better ensemble combination
- **What:** replace "weights ∝ 1/MAE² over 14 days" with **Bernstein Online Aggregation**, per hour block. Even better,
  **CRPS learning** (Berrisch & Ziel, IJF 2024), which combines whole quantile forecasts and gave significant CRPS gains on
  day-ahead prices against uniform combination.
- **Why:** BOA comes with optimal convergence guarantees, and CRPS learning adapts the point and band combination together.
  It needs little new code (BOA is about 50 lines of Python; the R package `profoc` is the reference implementation).

### 5. Hour- and side-conditional band (calibration only)
- **What:** run ACI separately by side and by hour block (nights, morning, midday, evening), which is a Mondrian-style
  conformal method. Or use width-adaptive conformal on a heteroscedastic quantile model (Sebastián et al.).
- **Why:** the current ACI is per side but global across hours. Live, 27 % of night hours fall below the band while the
  evening sits above it. This won't fix surges, which is ADR-0002's finding, but it should bring calm-hour coverage back
  toward 80 %.
- **Literature:** online conformalized NN ensembles improved hourly coverage on German and Italian prices
  (Brusaferri et al., Applied Energy 2025). SPCI and EnbPI have been used for day-ahead and balancing prices.

### 6. Foundation-model member
- **What:** zero-shot Chronos-2 or TabPFN-TS **with covariates** as a fifth candidate member, tested in shadow.
- **Evidence is mixed:** Chronos-Bolt and Time-MoE match traditional models on 5 European markets without covariates.
  Lipiecki & Weron find that the value depends on the model and on the decision problem (they include battery arbitrage).
  A 2026 study raises data-contamination and distribution-shift risks. Cheap to try; don't expect a big gain.

### 7. Evaluation and decision process
- **The CV months didn't contain this winter's coupled-surge regime,** which is why CV-adopted ideas look weak live and
  CV-rejected ideas sometimes look good recently.
- **The shadow framework is the cleanest test available.** Run **every new candidate (ideas 1 to 6) as a shadow from day
  one**, with a single pre-registered decision date and a Holm correction across candidates, alongside the CV rule.
- **Add live CRPS and pinball scores**, not only MAE and coverage, so band changes are judged on calibration *and* sharpness.

## 4. Not recommended
- **More band variants built from past errors alone:** shown not to reach surges.
- **More fuel-price features:** fuels and gas flows have already failed. Gas still matters, but through the regional price
  level that idea 1 captures.
- **A big deep-learning model on Bulgarian data alone:** too little data and too few surges; pooling (idea 1) comes first.

## 5. Suggested order
1. Idea 7 first (cheap, and it improves every later decision): live CRPS, and a shadow slot for each candidate.
2. Idea 1 (largest modelling change, and the most promising). Pre-register, test on CV, and shadow it.
3. Idea 3 inside the pooled model; start the regional outage snapshots (idea 2) now so their history accumulates.
4. Ideas 4 and 5 (combination and calibration on top of the new members).
5. Idea 6 as an optional extra shadow.

## Sources
- ACER, 2024 SEE price spikes: https://www.acer.europa.eu/news/after-2024-electricity-price-spikes-southeast-europe-acer-recommends-measures-mitigate-future-periods-system-stress-region
- ACER, cross-zonal capacity in SEE: https://acer.europa.eu/monitoring/MMR/crosszonal-electricity-trade-capacities-2026
- REKK policy brief (Core CNECs and regional peaks): https://rekk.hu/downloads/projects/rekk_policybrief_en_2025_06%201.pdf
- Spillover-aware graph model across European zones: https://arxiv.org/pdf/2606.07014.pdf
- Cross-market meta-learning: https://arxiv.org/pdf/2610.17387
- Asynchronous cross-border data: https://arxiv.org/html/2507.13250v1
- Pan-European zone benchmark (IAEE): https://app.iaee.org/abstract/abstract-487.pdf
- Berrisch & Ziel, multivariate CRPS learning: https://arxiv.org/abs/2303.10019
- CRPS learning (BOA): https://ar5iv.arxiv.org/html/2102.00968
- Adaptive probabilistic forecasting of French spot prices: https://arxiv.org/html/2405.15359v1
- ENTSO-E unavailability of generation units: https://transparency.entsoe.eu/outage-domain/r2/unavailabilityOfProductionAndGenerationUnits/show
- ENTSO-E, managing critical grid situations: https://docstore.entsoe.eu/Documents/News/entso-e_Managing_Critical_Grid_Situations_web.pdf
- Outage data quality (Reading): https://centaur.reading.ac.uk/105098/1/outage_paper.pdf
- Brusaferri et al., online conformalized ensembles: https://arxiv.org/pdf/2404.02722.pdf
- Width-adaptive conformal inference: https://arxiv.org/html/2406.14904v2
- Conformal (EnbPI/SPCI) for electricity prices: https://cora.ucc.ie/server/api/core/bitstreams/02f7fc71-35f6-4c2a-922b-cce767964e2e/content
- Gibbs & Candès, adaptive conformal inference: https://arxiv.org/pdf/2202.07282
- TSFM benchmark for EPF (Hornek et al.): https://arxiv.org/abs/2506.08113
- Lipiecki & Weron, foundation models and battery arbitrage: https://arxiv.org/pdf/2609.00089
- TSFMs for EPF, contamination and covariates: https://arxiv.org/pdf/2607.02623
