# Model validation tool

A Streamlit app for comparing calibration strategies of a hydrological model at
several stream gauges.

- **Map:** each gauge is a dot, colored by a performance metric (NSE, CPM scores
  or volume ratio) of the best case found by a chosen strategy.
- **Hydrograph:** click a gauge to see observed discharge (black dots) and the
  best-case simulation of each calibration strategy (colored lines). The line
  style shows the criterion used to pick the best case.
- **Flow duration curve / Q-Q plot:** switch between the two next to the
  hydrograph.
- **Performance summary:** a table of the metrics for each strategy at the
  selected gauge, a year-by-year view of NSE or volume ratio at that gauge, and
  a comparison across all gauges.
- **Dataset and year:** pick a data folder (e.g. the calibration example data,
  the AORC validation runs in `AORC_validation_2020_2025/`, the 2017–2023
  calibration runs in `compare_data_2017_2023/`, or those calibrations
  validated on 2024–2026 with MRMS + HRRR forcing in
  `compare_MRMS_HRRR_24_26/`) and a calendar year
  in the sidebar. With a year selected, the map, plots and tables show that
  year only. NSE and volume ratio are recomputed from the series for that year.
  The CPM scores are available for all years only.

Observed discharge is shown as measured (m³/s). Each simulated series is
rescaled to the observed mean (`sim / mean(sim) * mean(obs)`), so the plots
compare shape and timing. Volume bias appears in the table's volume ratio column.

## Running it

```
pip install -r requirements.txt
streamlit run app.py
```

## Example data

The `example_data/` folder is **example data**. The app loads it by default so
it runs out of the box. It contains five calibration strategies (NSGA-II, Sobol,
TuRBO, DDS and MOGP Pareto) for five USGS gauges in the Indian River Lagoon
basin, Florida, from 2017 to 2019:

| Gauge | USGS ID | Time step |
|---|---|---|
| CraneCreek | 02249500 | hourly |
| Turkey | 02250030 | daily |
| EauGallie | 02249007 | hourly |
| NorthProngSaintSeb | 02251500 | hourly |
| SouthProngSaintSeb | 02251000 | hourly |

Any folder next to `app.py` that holds a `meta.json` shows up in the sidebar's
**Dataset** list. To use results stored elsewhere, point the app at them (this
folder becomes the default):

```
COMPARE_DATA_DIR=/path/to/compare_data streamlit run app.py
```

(PowerShell: `$env:COMPARE_DATA_DIR = "C:\path\to\compare_data"; streamlit run app.py`)

### Data layout

| File | Contents |
|---|---|
| `meta.json` | Strategies (label, color; optionally `"running": true` and an `evaluations` count for a run still in progress), gauges, metrics and their display names, best-case criteria and bases, and an optional `period` (forcing, run dates) |
| `evaluations.parquet` | One row per evaluation: `strategy`, `id`, overall metrics, and per-gauge metrics as `<metric>@<gauge>` |
| `picks.parquet` | Best case per `strategy`, `gauge`, `criterion` and `basis` (`mean` of gauges or this `gauge`), as `eval_id` |
| `series_<gauge>.parquet` | Time-indexed (`time_utc`) discharge: an `observed` column and one `<strategy>\|<eval_id>` column per simulation |
| `runtimes.csv` *(optional)* | One row per `strategy`; its other columns (e.g. run time) are added to the summary table |

## Forecast tester

```
streamlit run forecast_tester.py
```

Pick a hindcast (any data folder above, e.g. `compare_MRMS_HRRR_24_26/`), one
or more forecast files (any parquet in `forecasts/`, or `FORECAST_FILE`) and a
forecast cycle. The hydrograph shows the observed discharge, the hindcast of
each strategy and every forecast issued in that cycle, each file in its own
color (optionally the cycles just before, the reference runs and persistence).
Tabs below show a summary and the values of this cycle, NSE / MAE / mean error by
lead time over all cycles, and a heatmap of the forecast error by cycle and lead
time.

A forecast file has one row per value: `issue_time`, `valid_time`, `lead_h`,
`watershed` (the gauge name), `q_forecast` (m³/s) and optionally `q_reference`
(the same model run with the analysis forcing). When `q_reference` is present,
the app finds the hindcast simulation it reproduces and the time shift between
the two files, and draws the forecasts on the hindcast's clock (you can override
the shift under *Forecast clocks*). By default simulations are rescaled to the
observed mean as in `app.py` (`sim / mean(sim) × mean(obs)` over the whole
hindcast); a forecast gets the factor of the hindcast its model reproduces.

### NWM forecasts

`forecasts/nwm_short_range.parquet` holds the National Water Model (v3.1)
short-range forecasts at the five gauges: hourly cycles, leads 1–18 h, HRRR
forcing. Lead 0 and `q_reference` are the NWM analysis and assimilation run
(`analysis_assim`, tm00), which nudges the model toward the USGS gauges.
NWM streamflow is instantaneous at the valid time (UTC). The NWM reach at each
gauge is the `nwm_feature_id` column of `gauges.csv` (from the USGS NLDI,
checked against the NOAA water API). Re-create the file or fetch another period
with:

```
python fetch_nwm_forecasts.py --start 2026-10-30T00 --end 2026-11-05T23
```

It reads only the two compressed chunks holding the gauges' reaches from each
file in NOAA's public bucket (about 2 MB of each 12 MB file). The forecast
tester shows every file in `forecasts/` together, each in its own color. NWM
matches no hindcast, so it is not rescaled, and drawn 1 h earlier than its published times: NWM time stamps mark the end of the hour, the observations are labeled at its start (the NWM analysis matches the observations best with that shift at the gauges it assimilates).

Observations come from `observations/<gauge>.csv` (columns `time_utc`,
`observed` in m³/s) when it exists, otherwise from the hindcast's
`series_<gauge>.parquet`. The CSVs hold hourly USGS discharge for all five
gauges from 2017-01-01 to the last complete hour. Update them with:

```
python fetch_usgs_observations.py                 # 2017-01-01 to now, all gauges
python fetch_usgs_observations.py --start 2026-12-01 --gauges Turkey
```

The hourly value at t is the mean of the 15-minute USGS readings (parameter
00060) in [t, t + 1 h), UTC. These are the same values as the hourly observations
in the hindcast folders; every overlapping hour matches.

Turkey Creek (USGS 02250030) is tidally affected, so its `observed` is the USGS
**tidally filtered discharge** (parameter 72137, hourly). That is what a
rainfall-runoff model should be compared with. Its `observed_raw` is the hourly
mean of the 15-minute discharge, as for the other gauges. It carries the tide:
flows reverse and peaks double on the ebb. The filtered series is published a
day or two behind the raw one.

South Prong Saint Sebastian (02251000) also publishes a filtered series, but its
raw discharge shows no tide, so it keeps 00060.

Gauge locations and drainage areas are in `gauges.csv` (one row per gauge, with
`gauge`, `site_no`, `site_name`, `lat`, `lon`, `usgs_area_km2`).
