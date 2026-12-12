# The forecast data feed (API v1)

Tomorrow's Bulgarian day-ahead price forecast, with its 10–90 % band, as files you can read without a server. The daily
workflow rewrites and commits them after each live forecast, normally between 09:00 and 10:15 UTC on the day before
delivery (the auction closes at 11:00 UTC). Forecast and analysis only; not trading or investment advice.

| File | Format | What it holds |
|---|---|---|
| `reports/api/v1/forecast_latest.json` | JSON | The latest forecast: 24 hours (23 or 25 on clock-change days), band, summary, 15-minute shape |
| `reports/forecast_next_day.csv` | CSV | The same forecast as a table, one row per hour, with the model's internal columns |
| `reports/api/v1/track_record.json` | JSON | Every live day scored against the published prices, with the naive baseline |
| `reports/api/v1/index.json` | JSON | The list of payloads and their schemas |

Raw URLs (branch `main`):
`https://raw.githubusercontent.com/aleks-al-aleksandrov/energy-market-analytics/main/reports/api/v1/forecast_latest.json`
and the same prefix for the other files.

## forecast_latest.json

The machine-readable contract is [`reports/api/v1/schema/forecast_latest.schema.json`](../reports/api/v1/schema/forecast_latest.schema.json)
(JSON Schema 2020-12); `tests/test_data_feed_schema.py` checks every change against it.

| Field | Meaning |
|---|---|
| `available` | `false` (with `reason`) before the first forecast; everything below is then absent |
| `delivery_day` | The auction's delivery day, `YYYY-MM-DD` |
| `generated_at`, `age_hours`, `stale` | When the forecast was made (Sofia time, ISO 8601), its age, and `true` once it is older than 30 hours: a stale file means the daily run failed, so do not trade on it |
| `unit`, `timezone` | Always `EUR/MWh` and `Europe/Sofia` |
| `hours[]` | One entry per delivery hour: `timestamp_utc` (start of the hour, UTC), `time_local` and `hour_local` (start in Sofia time; `hour_local` 17 is the period 17:00–18:00), `forecast`, `p10`, `p90`, `spike_probability` (0–1 or null), `cross_check` (a second model, for disagreement only) |
| `band` | `level` is always `10-90 %`; `calibrated_as_of` is the day the band was last recalibrated |
| `summary` | Mean, min and max with their hours, the cheapest and dearest 3-hour windows, the widest spike probability, and whether two models disagree by more than 10 % |
| `ensemble` | Today's blend weights and the rule that set them (may be null) |
| `quarters[]` | 15-minute shape of the same day (may be null) |

How good is it? Read `track_record.json` (or the dashboard's Forecast page) before using the numbers: the live record
says how often the band held and whether the model beat the "same hour yesterday" rule.

## Versioning

Within `v1`, fields may be **added**; a client should ignore fields it does not know. A field that is removed, renamed or
changes type, or a change of meaning (another band level, another time base), goes to `reports/api/v2/`, and `v1` keeps
being written for at least 60 days after the change is announced in `CHANGELOG.md`.
