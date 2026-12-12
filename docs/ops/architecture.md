# Architecture: from sources to the dashboards

One picture of the daily path, with the checks where they sit (the hexagons). The weekly retrain uses the same ingest
and feature code; the back-test and the studies under `src/experiments/` sit beside it and never feed the live run except
through a rule written in advance (ADR-0004).

```mermaid
flowchart LR
    subgraph sources[Sources]
        E[ENTSO-E<br/>prices, load forecast,<br/>generation, flows]
        W[Open-Meteo<br/>weather forecast D-1]
        G[TTF gas, ENTSOG,<br/>outages]
    end

    subgraph ingest[Ingest  src/ingest.py]
        I[monthly Parquet cache<br/>retries per request]
        V{{validate.py<br/>coverage, staleness,<br/>stuck feed}}
        Q{{quality.py<br/>range, stuck, coverage<br/>per source}}
        A[(asof.py + vintage.py<br/>what was known when)]
    end

    subgraph model[Forecast  src/predict_next_day.py]
        F[features.py<br/>+ res_proxy.py wind/solar<br/>+ gaps.py price gaps]
        S{{skew.py<br/>live vs training range}}
        R{{registry.py<br/>checksums, schema}}
        M[four members<br/>LightGBM, Ridge,<br/>level LightGBM, LEAR]
        EN[ensemble.py<br/>weights from the<br/>last 14 days' errors]
        B[calibrate.py<br/>adaptive conformal<br/>10-90 % band]
        FB[fallback.py<br/>LightGBM alone, then naive]
        C{{contracts.py<br/>output schema}}
    end

    subgraph after[After publishing]
        T[track_record.py<br/>live scores at<br/>published prices]
        AL{{live_alarm.py<br/>ok / watch / re-test,<br/>rules fixed in advance}}
        SH[shadow.py<br/>candidates scored,<br/>never published]
        OI[ops_issues.py<br/>issues that open<br/>and close themselves]
        MA[model_age.py<br/>retrain when the<br/>models are a week old]
    end

    subgraph out[Outputs]
        CSV[(reports/<br/>forecast, logs,<br/>manifest)]
        ST[Streamlit dashboard<br/>app/]
        API[static JSON API<br/>export_api.py]
        WEB[Next.js site<br/>web/]
    end

    E & W & G --> I --> V --> Q --> F
    I --> A
    F --> S --> M
    R --> M
    M --> EN --> B --> C --> CSV
    M -. model failure .-> FB --> C
    Q -. impossible input .-> FB
    CSV --> T --> AL --> OI
    CSV --> SH
    CSV --> MA
    CSV --> ST
    CSV --> API --> WEB
```

## Where each check stops a bad forecast

| Check | Catches | Then |
|---|---|---|
| `validate.py` | a source that stopped updating, too few hours | before the last chance the run stops and a later trigger retries |
| `quality.py` | physically impossible values (price outside −500…4000 EUR/MWh, negative load) | those inputs never reach the model; the labelled naive backup is published |
| `gaps.py` | recent prices not yet published | each missing hour is filled from the newest day that has it; the day is left out of the live scores |
| `skew.py` | a live feature missing or outside the training range | recorded in `reports/feature_skew.csv`, shown in the manifest |
| `registry.py` | a model file whose hash is not in git, or a newer schema | the bundle is refused and the backup chain runs |
| `contracts.py` | an output with the wrong columns, hours or types | the forecast is not written; the run fails loudly |
| `live_alarm.py` | live skill, band coverage or band score off the back-test | watch / re-test, a banner on the dashboard, an issue; never a silent model change |
| `steps.py` | any step's failure | recorded with its error type in `reports/run_manifest.json`; optional steps never block publishing |

The runbook says what to do when one of them fires: [runbook.md](runbook.md).
