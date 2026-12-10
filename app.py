"""Compare calibration strategies at the IRL gauges.

Run with:  streamlit run app.py
Every folder next to this file that holds a meta.json (the example data in
./example_data, the AORC validation runs in ./AORC_validation_2020_2025, the
2017-2023 calibration runs in ./compare_data_2017_2023, their MRMS + HRRR
validation in ./compare_MRMS_HRRR_24_26, ...) can be picked in the sidebar. COMPARE_DATA_DIR adds another folder and makes it
the default.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
EXAMPLE_DATA_DIR = (APP_DIR / "example_data").resolve()

EXTRA_METRICS = {"volume_ratio": "Volume ratio"}  # ideal value 1, not "higher is better"
YEARLY = ("NSE", "volume_ratio")  # metrics that can be recomputed from the series for a single year
ALL_YEARS = "All years"
DASHES = ["solid", "dash", "dot", "dashdot"]
DEFAULT_COLOR = "#ff7f0e"
PROBS = np.linspace(0.0005, 0.9995, 600)  # quantile grid for the FDC and Q-Q plots
PLOT_HEIGHT = 460
BEST_STYLE = "font-weight: bold; color: #0a7d32"
GAUGE_TRACE = 1  # index of the clickable gauge trace in the map figure

st.set_page_config(page_title="Calibration comparison", layout="wide")


# --------------------------------------------------------------------------- data


def find_datasets() -> dict[str, Path]:
    """Data folders by name: COMPARE_DATA_DIR first (if set), then the example data, then any
    other folder next to app.py that holds a meta.json."""
    dirs = []
    if os.environ.get("COMPARE_DATA_DIR"):
        dirs.append(Path(os.environ["COMPARE_DATA_DIR"]).resolve())
    dirs.append(EXAMPLE_DATA_DIR)
    dirs += sorted(p.resolve() for p in APP_DIR.iterdir() if p.is_dir())
    found: dict[str, Path] = {}
    for d in dirs:
        if d in found.values() or not (d / "meta.json").is_file():
            continue
        found[d.name if d.name not in found else str(d)] = d
    return found


@st.cache_data
def load_meta(data_dir: Path) -> dict:
    return json.loads((data_dir / "meta.json").read_text())


@st.cache_data
def load_evaluations(data_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(data_dir / "evaluations.parquet").set_index(["strategy", "id"])


@st.cache_data
def load_picks(data_dir: Path) -> pd.Series:
    picks = pd.read_parquet(data_dir / "picks.parquet")
    return picks.set_index(["strategy", "gauge", "criterion", "basis"])["eval_id"]


GAUGES_CSV = APP_DIR / "gauges.csv"


@st.cache_data
def load_gauges(mtime: float) -> pd.DataFrame:  # mtime: reload when gauges.csv is edited
    return pd.read_csv(GAUGES_CSV, dtype={"site_no": str}).set_index("gauge")


@st.cache_data
def load_series(data_dir: Path, gauge: str) -> tuple[pd.DataFrame, float]:
    """Observed discharge as is (m³/s); each simulation rescaled to the observed mean.

    sim_scaled = sim / mean(sim) * mean(obs), so every curve is in m³/s with the observed volume
    and the plots compare shape and timing only (volume bias is reported in the table).
    """
    df = pd.read_parquet(data_dir / f"series_{gauge}.parquet")
    obs_mean = float(df["observed"].mean())
    sims = df.columns.drop("observed")
    df[sims] = df[sims] / df[sims].mean() * obs_mean
    return df, obs_mean


def _nse(obs: pd.Series, sim: pd.Series) -> float:
    ok = obs.notna() & sim.notna()
    o, s = obs[ok], sim[ok]
    denom = float(((o - o.mean()) ** 2).sum())
    return np.nan if len(o) < 2 or denom == 0 else 1 - float(((s - o) ** 2).sum()) / denom


def _volume_ratio(obs: pd.Series, sim: pd.Series) -> float:
    ok = obs.notna() & sim.notna()
    total = float(obs[ok].sum())
    return np.nan if total == 0 else float(sim[ok].sum()) / total


@st.cache_data
def yearly_scores(data_dir: Path, gauge: str) -> pd.DataFrame:
    """NSE and volume ratio of every simulation, calendar year by calendar year (UTC).

    Same definitions as evaluations.parquet, so the scores over the whole period match it:
    NSE on the simulation rescaled to the observed mean of the whole period (what the plots
    show), volume ratio on the raw simulation.
    """
    raw = pd.read_parquet(data_dir / f"series_{gauge}.parquet")
    obs = raw["observed"]
    sims = raw.columns.drop("observed")
    scaled = raw[sims] / raw[sims].mean() * obs.mean()
    years = raw.index.year
    records = []
    for y in np.unique(years):
        sel = years == y
        for col in sims:
            records.append(
                (col, int(y), _nse(obs[sel], scaled.loc[sel, col]), _volume_ratio(obs[sel], raw.loc[sel, col]))
            )
    return pd.DataFrame(records, columns=["column", "year", *YEARLY]).set_index(["column", "year"])


@st.cache_data
def load_runtimes(data_dir: Path) -> pd.DataFrame | None:
    """Optional runtimes.csv (strategy + any timing columns), merged into the table."""
    path = data_dir / "runtimes.csv"
    return pd.read_csv(path).set_index("strategy") if path.exists() else None


DATASETS = find_datasets()
if not DATASETS:
    st.error("No data folder found: expected a folder with a meta.json next to app.py, or COMPARE_DATA_DIR.")
    st.stop()
if st.session_state.get("dataset") not in DATASETS:
    st.session_state.dataset = next(iter(DATASETS))
DS = st.session_state.dataset  # chosen in the sidebar; read here so the data loads first
DATA_DIR = DATASETS[DS]
USING_EXAMPLE = DATA_DIR == EXAMPLE_DATA_DIR

meta = load_meta(DATA_DIR)
evals = load_evaluations(DATA_DIR)
picks = load_picks(DATA_DIR)
gauges = load_gauges(GAUGES_CSV.stat().st_mtime).reindex(meta["gauges"])
runtimes = load_runtimes(DATA_DIR)

STRATEGIES = [s["label"] for s in meta["strategies"]]
COLORS = {s["label"]: s["color"] for s in meta["strategies"]}
METRICS = meta["metrics"] + list(EXTRA_METRICS)
METRIC_NAMES = {**meta["metric_names"], **EXTRA_METRICS}
YEAR_METRICS = [m for m in METRICS if m in YEARLY]
N_EVALS = evals.groupby(level="strategy").size()
YEARS = sorted({int(y) for g in gauges.index for y in yearly_scores(DATA_DIR, g).index.unique("year")})


def criterion_name(c: str) -> str:
    return "Sum of metrics" if c == "Sum" else METRIC_NAMES.get(c, c)


def pick(strategy: str, gauge: str, criterion: str, basis: str) -> int | None:
    eid = picks.get((strategy, gauge, criterion, basis))
    return None if eid is None else int(eid)


def metric_at(strategy: str, eval_id: int, metric: str, gauge: str) -> float:
    return float(evals.at[(strategy, eval_id), f"{metric}@{gauge}"])


def metric_value(strategy: str, eval_id: int, metric: str, gauge: str, year: int | None) -> float:
    """Metric over the whole period (year=None, from evaluations.parquet) or in one year."""
    if year is None:
        return metric_at(strategy, eval_id, metric, gauge)
    scores = yearly_scores(DATA_DIR, gauge)
    key = (f"{strategy}|{eval_id}", year)
    if metric not in scores.columns or key not in scores.index:
        return np.nan
    return float(scores.at[key, metric])


def period_name(year: int | None) -> str:
    return "all years" if year is None else str(year)


def quantiles(s: pd.Series) -> np.ndarray:
    v = s.dropna().to_numpy()
    return np.quantile(v, PROBS) if len(v) else np.full(PROBS.shape, np.nan)


# --------------------------------------------------------------------------- state

if st.session_state.get("gauge") not in gauges.index:
    st.session_state.gauge = gauges.index[0]

# Apply a click on the map before the gauge selector is drawn, so both stay in sync.
# Only a *new* selection overrides the selector.
_map_state = st.session_state.get("map")
_points = _map_state["selection"]["points"] if _map_state else []
_sel = tuple((p.get("curve_number"), p.get("point_index")) for p in _points)
if _sel and _sel != st.session_state.get("_last_map_sel"):
    st.session_state._last_map_sel = _sel
    curve, idx = _sel[0]
    if curve == GAUGE_TRACE and idx is not None:
        st.session_state.gauge = gauges.index[idx]

# --------------------------------------------------------------------------- sidebar

with st.sidebar:
    st.selectbox(
        "Dataset",
        list(DATASETS),
        key="dataset",
        help="Folders next to app.py that hold a meta.json (plus COMPARE_DATA_DIR, if set).",
    )
    st.selectbox("Gauge", list(gauges.index), key="gauge", help="Or click a gauge on the map.")
    year_choice = st.select_slider(
        "Year",
        [ALL_YEARS, *YEARS],
        key=f"year|{DS}",
        help="Show one calendar year (UTC). For a single year the metrics are NSE and volume ratio, "
        "recomputed from the series; the CPM scores exist for all years only.",
    )
    year = None if year_choice == ALL_YEARS else int(year_choice)

    st.header("Best case")
    criteria = st.multiselect(
        "Best case by",
        meta["criteria"],
        default=["Sum"] if "Sum" in meta["criteria"] else meta["criteria"][:1],
        format_func=criterion_name,
        help="One curve per strategy and criterion (line style = criterion).",
    )
    basis = st.radio(
        "Ranked on",
        list(meta["bases"]),
        format_func=meta["bases"].get,
        help="Best parameter set for the mean of all gauges, or for this gauge alone.",
    )
    strategies = st.multiselect("Strategies", STRATEGIES, default=STRATEGIES)
    show_default = st.checkbox("Show default parameters (eval 0)", value=False)

    st.header("Map")
    map_metric = st.selectbox(
        "Color gauges by",
        METRICS if year is None else YEAR_METRICS,
        format_func=METRIC_NAMES.get,
        key=f"map_metric|{DS}|{year is None}",
    )
    map_strategy = st.selectbox("Strategy", STRATEGIES, key=f"map_strategy|{DS}")
    map_criterion = st.selectbox(
        "Best case by", meta["criteria"], format_func=criterion_name, key=f"map_crit|{DS}"
    )

gauge = st.session_state.gauge
ginfo = gauges.loc[gauge]
series, _ = load_series(DATA_DIR, gauge)
shown = series if year is None else series[series.index.year == year]  # what the plots show

# --------------------------------------------------------------------------- map

st.title("Calibration strategy comparison")
if USING_EXAMPLE:
    st.caption(
        "Showing the **example data** in `example_data/` (five Indian River Lagoon gauges, 2017–2019). "
        "Pick another dataset in the sidebar, or set `COMPARE_DATA_DIR` to add your own."
    )
else:
    period = meta.get("period", {})
    about = [f"`{DATA_DIR.name}/`"]
    if period.get("forcing"):
        about.append(f"{period['forcing']} forcing")
    if period.get("runs"):
        about.append(" to ".join(period["runs"]))
    elif YEARS:  # no period in meta.json: use the years in the series
        about.append(f"{YEARS[0]}–{YEARS[-1]}" if len(YEARS) > 1 else str(YEARS[0]))
    if period.get("scored_from"):
        about.append(f"scored from {period['scored_from']}")
    st.caption("Showing " + ", ".join(about) + ".")

running = [s for s in meta["strategies"] if s.get("running")]
if running:
    st.caption(
        "Still running, results may change: "
        + "; ".join(
            f"**{s['label']}**" + (f" ({s['evaluations']:,} evaluations so far)" if s.get("evaluations") else "")
            for s in running
        )
        + "."
    )

map_values = []
for g in gauges.index:
    eid = pick(map_strategy, g, map_criterion, basis)
    map_values.append(np.nan if eid is None else metric_value(map_strategy, eid, map_metric, g, year))
map_values = np.array(map_values)
finite = map_values[np.isfinite(map_values)]

if map_metric == "volume_ratio":
    span = float(np.max(np.abs(finite - 1))) if finite.size else 1.0
    color_kw = dict(colorscale="RdBu", cmin=1 - (span or 1.0), cmax=1 + (span or 1.0))
else:
    lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    color_kw = dict(colorscale="Viridis", cmin=lo, cmax=hi)

map_fig = go.Figure()
map_fig.add_trace(  # halo + label under the selected gauge (drawn first so it sits below)
    go.Scattermap(
        lat=[ginfo["lat"]],
        lon=[ginfo["lon"]],
        mode="markers+text",
        marker=dict(size=30, color="black", opacity=0.35),
        text=[gauge],
        textposition="top right",
        textfont=dict(size=13, color="black"),
        hoverinfo="skip",
        showlegend=False,
    )
)
map_fig.add_trace(  # GAUGE_TRACE: the clickable gauges
    go.Scattermap(
        lat=gauges["lat"],
        lon=gauges["lon"],
        mode="markers",
        marker=dict(
            size=18,
            color=map_values,
            colorbar=dict(title=dict(text=METRIC_NAMES[map_metric], side="right"), thickness=14),
            **color_kw,
        ),
        unselected=dict(marker=dict(opacity=1)),
        customdata=[[g, site, float(v)] for g, site, v in zip(gauges.index, gauges["site_no"], map_values)],
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>USGS %{customdata[1]}<br>"
            f"{METRIC_NAMES[map_metric]}: " + "%{customdata[2]:.3f}<extra></extra>"
        ),
        showlegend=False,
    )
)
map_fig.update_layout(
    map=dict(
        style="carto-positron",
        center=dict(lat=float(gauges["lat"].mean()), lon=float(gauges["lon"].mean())),
        zoom=8.4,
    ),
    margin=dict(l=0, r=0, t=0, b=0),
    height=420,
    clickmode="event+select",
)

map_col, info_col = st.columns([3, 1])
with map_col:
    st.caption(
        f"Color: {METRIC_NAMES[map_metric]} in {period_name(year)} of the {map_strategy} best case by "
        f"{criterion_name(map_criterion).lower()} ({meta['bases'][basis].lower()}). Click a gauge to select it."
    )
    st.plotly_chart(map_fig, key="map", on_select="rerun", selection_mode="points", config={"scrollZoom": True})
with info_col:
    st.subheader(gauge)
    st.markdown(
        f"**{ginfo['site_name']}**  \n"
        f"USGS [{ginfo['site_no']}](https://waterdata.usgs.gov/monitoring-location/USGS-{ginfo['site_no']}/)"
    )
    st.metric(
        "Observed mean flow" + ("" if year is None else f" ({year})"),
        "—" if shown.empty else f"{shown['observed'].mean():.3f} m³/s",
    )
    st.metric("Drainage area (USGS)", f"{ginfo['usgs_area_km2']:.1f} km²")
    if not shown.empty:
        st.caption(f"{shown.index.min():%Y-%m-%d} to {shown.index.max():%Y-%m-%d}, {len(shown):,} time steps")

# --------------------------------------------------------------------------- curves

curves = []  # one per (strategy, eval id); criteria picking the same run share a curve
for s in strategies:
    by_id: dict[int, list[str]] = {}
    for c in criteria:
        eid = pick(s, gauge, c, basis)
        if eid is not None:
            by_id.setdefault(eid, []).append(c)
    for eid, crits in by_id.items():
        col = f"{s}|{eid}"
        if col in series:
            curves.append(
                dict(
                    column=col,
                    color=COLORS[s],
                    dash=DASHES[criteria.index(crits[0]) % len(DASHES)],
                    label=f"{s} · {', '.join(crits)} (#{eid})",
                )
            )
if show_default:
    default_col = next((c for c in series.columns if c.endswith("|0")), None)
    if default_col:
        curves.append(dict(column=default_col, color=DEFAULT_COLOR, dash="dashdot", label="Default parameters (#0)"))

Y_LABEL = "Discharge (m³/s)"

st.divider()
if not curves:
    st.info("Select at least one strategy and one criterion in the sidebar.")
elif shown.empty:
    st.info(f"No data at {gauge} in {year}.")
else:
    hydro_col, dist_col = st.columns([2, 1])

    with hydro_col:
        log_y = st.toggle("Log scale", value=False, key="hydro_log")
        hfig = go.Figure()
        hfig.add_trace(
            go.Scattergl(
                x=shown.index,
                y=shown["observed"],
                mode="markers",
                marker=dict(color="black", size=3),
                name="Observed",
            )
        )
        for c in curves:
            hfig.add_trace(
                go.Scattergl(
                    x=shown.index,
                    y=shown[c["column"]],
                    mode="lines",
                    line=dict(color=c["color"], dash=c["dash"], width=1.6),
                    name=c["label"],
                )
            )
        hydro_title = gauge if year is None else f"{gauge}, {year}"
        hfig.update_layout(
            height=PLOT_HEIGHT,
            margin=dict(l=10, r=10, t=30, b=10),
            title=dict(
                text=f"{hydro_title}: discharge (simulated rescaled to the observed mean of all years)",
                font=dict(size=14),
            ),
            yaxis=dict(title=Y_LABEL, type="log" if log_y else "linear"),
            legend=dict(orientation="h", yanchor="top", y=-0.12, font=dict(size=11)),
            hovermode="x unified",
        )
        st.plotly_chart(hfig, key="hydro")

    with dist_col:
        view = st.segmented_control(
            "View", ["Duration curve", "Q-Q plot"], default="Duration curve", label_visibility="collapsed"
        ) or "Duration curve"
        q_obs = quantiles(shown["observed"])
        dfig = go.Figure()
        if view == "Duration curve":
            exceed = (1 - PROBS) * 100
            dfig.add_trace(
                go.Scatter(x=exceed, y=q_obs, mode="markers", marker=dict(color="black", size=4), name="Observed")
            )
            for c in curves:
                dfig.add_trace(
                    go.Scatter(
                        x=exceed,
                        y=quantiles(shown[c["column"]]),
                        mode="lines",
                        line=dict(color=c["color"], dash=c["dash"], width=1.8),
                        name=c["label"],
                    )
                )
            dfig.update_layout(
                xaxis=dict(title="Exceedance probability (%)"),
                yaxis=dict(title=Y_LABEL, type="log"),
                title=dict(text="Flow duration curve", font=dict(size=14)),
            )
        else:
            lo, hi = np.nanmin(q_obs[q_obs > 0], initial=np.inf), np.nanmax(q_obs)
            for c in curves:
                q_sim = quantiles(shown[c["column"]])
                dfig.add_trace(
                    go.Scatter(
                        x=q_obs,
                        y=q_sim,
                        mode="lines",
                        line=dict(color=c["color"], dash=c["dash"], width=1.8),
                        name=c["label"],
                    )
                )
                lo = min(lo, np.nanmin(q_sim[q_sim > 0], initial=lo))
                hi = max(hi, np.nanmax(q_sim))
            dfig.add_trace(
                go.Scatter(
                    x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="black", dash="dot", width=1), name="1:1"
                )
            )
            dfig.update_layout(
                xaxis=dict(title="Observed discharge (m³/s)", type="log"),
                yaxis=dict(title="Simulated discharge (m³/s)", type="log"),
                title=dict(text="Q-Q plot", font=dict(size=14)),
            )
        dfig.update_layout(height=PLOT_HEIGHT, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
        st.plotly_chart(dfig, key="dist")

# --------------------------------------------------------------------------- tables

st.divider()
st.subheader("Performance summary")

TABLE_METRICS = METRICS if year is None else YEAR_METRICS  # CPM scores exist for all years only
HIGHER_BETTER = [METRIC_NAMES[m] for m in TABLE_METRICS if m not in EXTRA_METRICS]
RATIO_COLS = [METRIC_NAMES[m] for m in TABLE_METRICS if m in EXTRA_METRICS]
SHOW_N_EVALS = int(N_EVALS.max()) > 1  # a validation run has one evaluation per strategy


def style_table(df: pd.DataFrame, higher_better: list[str], ratio: list[str]):
    sty = df.style.format(precision=3, na_rep="—")
    if higher_better:
        sty = sty.highlight_max(subset=higher_better, props=BEST_STYLE)
    for col in ratio:
        dist = (df[col] - 1).abs()
        sty = sty.apply(lambda s, d=dist: np.where(d == d.min(), BEST_STYLE, ""), subset=[col])
    return sty


selected = [  # (strategy, criterion, eval id) of every best case shown at this gauge
    (s, c, eid) for s in strategies for c in criteria if (eid := pick(s, gauge, c, basis)) is not None
]
NO_SELECTION = "Select at least one strategy and one criterion in the sidebar."

tab_gauge, tab_years, tab_all = st.tabs(
    [gauge if year is None else f"{gauge}, {year}", f"{gauge} by year", "All gauges"]
)

with tab_gauge:
    rows = []
    for s, c, eid in selected:
        row = {"Strategy": s, "Best by": criterion_name(c), "Eval id": eid}
        for m in TABLE_METRICS:
            row[METRIC_NAMES[m]] = metric_value(s, eid, m, gauge, year)
        if SHOW_N_EVALS:
            row["Evaluations"] = int(N_EVALS.get(s, 0))
        if runtimes is not None and s in runtimes.index:
            row.update(runtimes.loc[s].to_dict())
        rows.append(row)
    if rows:
        table = pd.DataFrame(rows)
        st.dataframe(style_table(table, HIGHER_BETTER, RATIO_COLS), hide_index=True)
        st.caption(
            f"Metrics in {period_name(year)} at {gauge} for each strategy's best case "
            f"({meta['bases'][basis].lower()}). Best value per column in green (volume ratio: closest to 1)."
            + ("" if year is None else " The CPM scores exist for all years only.")
            + ("" if runtimes is not None else " Run times are not available yet.")
        )
    else:
        st.info(NO_SELECTION)

with tab_years:
    gauge_years = sorted(int(y) for y in yearly_scores(DATA_DIR, gauge).index.unique("year"))
    if not selected:
        st.info(NO_SELECTION)
    else:
        year_metric = st.segmented_control(
            "Metric",
            YEAR_METRICS,
            default=YEAR_METRICS[0],
            format_func=METRIC_NAMES.get,
            key=f"year_metric|{DS}",
        ) or YEAR_METRICS[0]
        name = METRIC_NAMES[year_metric]
        yfig = go.Figure()
        if year is not None:  # highlight the year shown in the plots above
            yfig.add_vrect(x0=year - 0.5, x1=year + 0.5, fillcolor="gray", opacity=0.12, line_width=0)
        if year_metric == "volume_ratio":
            yfig.add_hline(y=1, line=dict(color="gray", dash="dot", width=1))
        rows = []
        for s, c, eid in selected:
            vals = [metric_value(s, eid, year_metric, gauge, y) for y in gauge_years]
            label = f"{s} · {c} (#{eid})"
            yfig.add_trace(
                go.Scatter(
                    x=gauge_years,
                    y=vals,
                    mode="lines+markers",
                    line=dict(color=COLORS[s], dash=DASHES[criteria.index(c) % len(DASHES)], width=2),
                    marker=dict(color=COLORS[s], size=8),
                    name=label,
                    hovertemplate="%{y:.3f}",
                )
            )
            rows.append(
                {
                    "Strategy": s,
                    "Best by": criterion_name(c),
                    "Eval id": eid,
                    **{str(y): v for y, v in zip(gauge_years, vals)},
                    ALL_YEARS: metric_at(s, eid, year_metric, gauge),
                }
            )
        yfig.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=30, b=10),
            title=dict(text=f"{gauge}: {name} by year", font=dict(size=14)),
            xaxis=dict(title="Year", dtick=1, showgrid=False),
            yaxis=dict(title=name),
            legend=dict(orientation="h", yanchor="top", y=-0.2, font=dict(size=11)),
            hovermode="x unified",
        )
        st.plotly_chart(yfig, key="by_year")

        by_year = pd.DataFrame(rows)
        cols = [str(y) for y in gauge_years] + [ALL_YEARS]
        if year_metric in EXTRA_METRICS:
            st.dataframe(style_table(by_year, [], cols), hide_index=True)
        else:
            st.dataframe(style_table(by_year, cols, []), hide_index=True)
        partial = [
            f"{y} covers {d.min():%b %d} to {d.max():%b %d}"
            for y in gauge_years
            if (d := series.index[series.index.year == y]).min().dayofyear > 2 or d.max().dayofyear < 364
        ]
        st.caption(
            f"{name} at {gauge} in each calendar year (UTC) for each strategy's best case "
            f"({meta['bases'][basis].lower()}). Best value per year in green"
            + (" (closest to 1)." if year_metric in EXTRA_METRICS else ".")
            + " NSE is computed on the simulation rescaled to the observed mean of all years (as plotted); "
            "volume ratio on the raw simulation."
            + (f" Partial years: {'; '.join(partial)}." if partial else "")
        )

with tab_all:
    all_rows = {}
    for s in strategies:
        vals = {}
        for g in gauges.index:
            eid = pick(s, g, map_criterion, basis)
            vals[g] = np.nan if eid is None else metric_value(s, eid, map_metric, g, year)
        all_rows[s] = vals
    if all_rows:
        wide = pd.DataFrame(all_rows).T
        wide["Mean"] = wide.mean(axis=1)
        wide.index.name = "Strategy"
        wide = wide.reset_index()
        cols = list(gauges.index) + ["Mean"]
        if map_metric in EXTRA_METRICS:
            st.dataframe(style_table(wide, [], cols), hide_index=True)
        else:
            st.dataframe(style_table(wide, cols, []), hide_index=True)
        st.caption(
            f"{METRIC_NAMES[map_metric]} in {period_name(year)} at each gauge for each strategy's best case by "
            f"{criterion_name(map_criterion).lower()} ({meta['bases'][basis].lower()}), the same selection as the map."
        )
