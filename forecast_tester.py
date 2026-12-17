"""Test past forecasts against observations and hindcasts at the IRL gauges.

Run with:  streamlit run forecast_tester.py

Pick a hindcast (any folder next to this file that holds a meta.json, as in app.py, e.g.
./compare_MRMS_HRRR_24_26) and a forecast file (any parquet in ./forecasts, e.g.
forecast_outlets.parquet). Then pick an issue time: the hydrograph shows the observed discharge,
the hindcast simulations and the forecast issued at that time.

A forecast file holds one row per forecast value, with columns
    issue_time, valid_time, lead_h, watershed (= gauge name), q_forecast (m³/s)
and optionally q_reference: the same model run with the analysis forcing (no forecast). When it is
there, the app finds which hindcast simulation it reproduces and the time shift between the two
files, and puts the forecasts on the hindcast's time axis. Several forecast files (e.g. your own and
the NWM short range from fetch_nwm_forecasts.py) can be shown together. FORECAST_FILE adds another.

Observations come from the hindcast's series files, unless ./observations/<gauge>.csv exists
(columns time_utc, observed in m³/s): then that file is used, e.g. hourly data for a gauge whose
hindcast only has daily observations.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
FORECAST_DIR = APP_DIR / "forecasts"
OBS_DIR = APP_DIR / "observations"
GAUGES_CSV = APP_DIR / "gauges.csv"
DEFAULT_HINDCAST = "compare_MRMS_HRRR_24_26"

FORECAST_COLORS = ["#1f77b4", "#ff7f0e", "#17becf", "#8c564b"]  # by forecast file; not used by the strategies
FORECAST_SYMBOLS = ["circle", "diamond", "square", "triangle-up"]
SOURCE_LABELS = {  # display names (forecast, reference run) of known forecast files
    "nwm_short_range.parquet": ("NWM short range", "NWM analysis"),
}
# Default clock shift of forecast files that match no hindcast. NWM time stamps are instantaneous at
# the end of the hour; the observations are hourly means labeled at the start of the hour. Shifted by
# -1 h, the NWM analysis matches the observations best at the gauges it assimilates (checked on the
# Oct 30 - Nov 5 2026 cycles at CraneCreek, EauGallie and SouthProngSaintSeb).
DEFAULT_SHIFT_H = {"nwm_short_range.parquet": -1}
PERSISTENCE_COLOR = "#bcbd22"
PLOT_HEIGHT = 480
GAUGE_TRACE = 1  # index of the clickable gauge trace in the map figure
MAX_SHIFT_H = 6  # time shifts tried when matching q_reference to a hindcast
MIN_OVERLAP = 24  # hours of overlap needed to trust a match
MATCH_TOLERANCE = 0.05  # median relative difference below which q_reference "is" a hindcast
TABLE_LEADS = (0, 1, 3, 6, 9, 12, 15, 18)

st.set_page_config(page_title="Forecast tester", layout="wide")


# --------------------------------------------------------------------------- data


def _naive_utc(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx


def find_hindcasts() -> dict[str, Path]:
    """Hindcast folders by name: every folder next to this file that holds a meta.json."""
    return {p.name: p for p in sorted(APP_DIR.iterdir()) if p.is_dir() and (p / "meta.json").is_file()}


def find_forecasts() -> dict[str, Path]:
    """Forecast files by name: FORECAST_FILE first (if set), then every parquet in ./forecasts."""
    files = []
    if os.environ.get("FORECAST_FILE"):
        files.append(Path(os.environ["FORECAST_FILE"]).resolve())
    if FORECAST_DIR.is_dir():
        files += sorted(FORECAST_DIR.glob("*.parquet"))
    found: dict[str, Path] = {}
    for f in files:
        if f.is_file() and f not in found.values():
            found[f.name if f.name not in found else str(f)] = f
    return found


@st.cache_data
def load_meta(data_dir: Path) -> dict:
    import json

    return json.loads((data_dir / "meta.json").read_text())


@st.cache_data
def load_picks(data_dir: Path) -> pd.Series:
    picks = pd.read_parquet(data_dir / "picks.parquet")
    return picks.set_index(["strategy", "gauge", "criterion", "basis"])["eval_id"]


@st.cache_data
def load_gauges(mtime: float) -> pd.DataFrame:  # mtime: reload when gauges.csv is edited
    return pd.read_csv(GAUGES_CSV, dtype={"site_no": str}).set_index("gauge")


@st.cache_data
def load_series(data_dir: Path, gauge: str) -> pd.DataFrame:
    """Observed and simulated discharge (m³/s) as stored: not rescaled, so the hindcasts and the
    forecasts are on the same footing."""
    path = data_dir / f"series_{gauge}.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["observed"], index=pd.DatetimeIndex([], name="time_utc"))
    df = pd.read_parquet(path)
    df.index = _naive_utc(pd.DatetimeIndex(df.index))
    return df.sort_index()


@st.cache_data
def load_observed(data_dir: Path, gauge: str) -> tuple[pd.Series, str | None]:
    """Observed discharge (m³/s) and the file it comes from: ./observations/<gauge>.csv if it
    exists (None otherwise: the hindcast's series file)."""
    path = OBS_DIR / f"{gauge}.csv"
    if path.exists():
        df = pd.read_csv(path, parse_dates=["time_utc"], index_col="time_utc")
        obs = df["observed"].dropna().astype(float)
        obs.index = _naive_utc(pd.DatetimeIndex(obs.index))
        return obs.sort_index(), f"observations/{path.name}"
    s = load_series(data_dir, gauge)
    return (s["observed"].dropna() if "observed" in s else pd.Series(dtype=float)), None


@st.cache_data
def scale_factors(data_dir: Path, gauge: str) -> dict[str, float]:
    """mean(obs) / mean(sim) of each simulation in series_<gauge>.parquet, the means taken over the whole
    hindcast series. Multiplying a simulation by it gives sim / mean(sim) * mean(obs), as in app.py."""
    s = load_series(data_dir, gauge)
    if s.empty or "observed" not in s:
        return {}
    obs_mean = float(s["observed"].mean())
    return {
        c: obs_mean / m for c in s.columns.drop("observed") if np.isfinite(m := float(s[c].mean())) and m > 0
    }


@st.cache_data
def series_span(data_dir: Path, gauges: tuple[str, ...]) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    spans = [(s.index.min(), s.index.max()) for g in gauges if not (s := load_series(data_dir, g)).empty]
    return (min(a for a, _ in spans), max(b for _, b in spans)) if spans else None


@st.cache_data
def load_forecasts(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path).rename(columns={"watershed": "gauge"})
    for col in ("issue_time", "valid_time"):
        df[col] = _naive_utc(pd.DatetimeIndex(pd.to_datetime(df[col])))
    df["lead_h"] = df["lead_h"].round().astype(int)
    return df.sort_values(["gauge", "issue_time", "lead_h"]).reset_index(drop=True)


@st.cache_data
def match_reference(data_dir: Path, fc_path: Path) -> pd.DataFrame:
    """How well q_reference (the forecast model run with analysis forcing) reproduces each hindcast
    column, for every time shift: hindcast(t + shift) vs q_reference(t).

    One row per (gauge, column, shift) with the median relative difference and the overlap.
    """
    fc = load_forecasts(fc_path)
    cols = ["gauge", "column", "shift_h", "err", "n"]
    if "q_reference" not in fc:
        return pd.DataFrame(columns=cols)
    ref = fc.groupby(["gauge", "valid_time"])["q_reference"].first()
    rows = []
    for g in ref.index.unique("gauge"):
        h = load_series(data_dir, g)
        r = ref.loc[g]
        rv = r.to_numpy()
        for col in h.columns.drop("observed", errors="ignore"):
            for k in range(-MAX_SHIFT_H, MAX_SHIFT_H + 1):
                hv = h[col].reindex(r.index + pd.Timedelta(hours=k)).to_numpy()
                ok = np.isfinite(hv) & np.isfinite(rv)
                if ok.sum() < MIN_OVERLAP:
                    continue
                d = np.abs(hv[ok] - rv[ok]) / np.maximum(np.abs(rv[ok]), 1e-3)
                rows.append((g, col, k, float(np.median(d)), int(ok.sum())))
    return pd.DataFrame(rows, columns=cols)


def best_match(matches: pd.DataFrame) -> dict | None:
    """The hindcast column and time shift that q_reference reproduces at most gauges."""
    if matches.empty:
        return None
    best = matches.loc[matches.groupby("gauge")["err"].idxmin()]
    best = best[best["err"] < MATCH_TOLERANCE]
    if best.empty:
        return None
    column, shift = best.groupby(["column", "shift_h"]).size().idxmax()
    agree = best[(best["column"] == column) & (best["shift_h"] == shift)]
    return dict(column=column, shift_h=int(shift), err=float(agree["err"].median()), gauges=list(agree["gauge"]))


def is_hourly(s: pd.DataFrame | pd.Series) -> bool:
    return len(s) > 1 and pd.Series(s.index).diff().median() <= pd.Timedelta(hours=1)


# --------------------------------------------------------------------------- scores


def _nse(obs: np.ndarray, sim: np.ndarray) -> float:
    ok = np.isfinite(obs) & np.isfinite(sim)
    o, s = obs[ok], sim[ok]
    denom = float(((o - o.mean()) ** 2).sum()) if len(o) else 0.0
    return np.nan if len(o) < 2 or denom == 0 else 1 - float(((s - o) ** 2).sum()) / denom


def _mae(obs: np.ndarray, sim: np.ndarray) -> float:
    d = sim - obs
    d = d[np.isfinite(d)]
    return float(np.abs(d).mean()) if len(d) else np.nan


def _bias(obs: np.ndarray, sim: np.ndarray) -> float:
    d = sim - obs
    d = d[np.isfinite(d)]
    return float(d.mean()) if len(d) else np.nan


SCORES = {
    "NSE": (_nse, "NSE (higher is better, 1 is perfect)"),
    "MAE": (_mae, "Mean absolute error (m³/s)"),
    "Mean error": (_bias, "Mean error, simulated − observed (m³/s)"),
}


def lead_table(fc_g: pd.DataFrame, obs: pd.Series, value: str) -> pd.DataFrame:
    """Issue time × lead time table of a forecast column (or of the observed values, value='obs')."""
    if value == "obs":
        vals = obs.reindex(fc_g["valid"]).to_numpy()
    elif value == "persistence":  # observed value at issue time, held for every lead
        vals = obs.reindex(fc_g["issue"]).to_numpy()
    else:
        vals = fc_g[value].to_numpy()
    return pd.DataFrame({"issue": fc_g["issue"], "lead": fc_g["lead_h"], "v": vals}).pivot(
        index="issue", columns="lead", values="v"
    )


def scores_by_lead(fc_g: pd.DataFrame, obs: pd.Series, value: str, score: str) -> pd.Series:
    o = lead_table(fc_g, obs, "obs")
    s = lead_table(fc_g, obs, value)
    fn = SCORES[score][0]
    return pd.Series({lead: fn(o[lead].to_numpy(), s[lead].to_numpy()) for lead in o.columns})


# --------------------------------------------------------------------------- choices

HINDCASTS = find_hindcasts()
FORECASTS = find_forecasts()
if not FORECASTS:
    st.error(f"No forecast file found: expected a parquet in {FORECAST_DIR} or FORECAST_FILE.")
    st.stop()
if not HINDCASTS:
    st.error("No hindcast found: expected a folder with a meta.json next to forecast_tester.py.")
    st.stop()

# Color and marker follow the file (its place in ./forecasts), not the selection.
SOURCE_COLOR = {name: FORECAST_COLORS[i % len(FORECAST_COLORS)] for i, name in enumerate(FORECASTS)}
SOURCE_SYMBOL = {name: FORECAST_SYMBOLS[i % len(FORECAST_SYMBOLS)] for i, name in enumerate(FORECASTS)}

if "fc_files" not in st.session_state:
    st.session_state.fc_files = list(FORECASTS)
st.session_state.fc_files = [n for n in st.session_state.fc_files if n in FORECASTS]
FC_NAMES = st.session_state.fc_files or [next(iter(FORECASTS))]
fc_raw = {n: load_forecasts(FORECASTS[n]) for n in FC_NAMES}
FC_START = min(df["valid_time"].min() for df in fc_raw.values())
FC_END = max(df["valid_time"].max() for df in fc_raw.values())


def covers_forecast(name: str) -> bool:
    span = series_span(HINDCASTS[name], tuple(load_meta(HINDCASTS[name])["gauges"]))
    return span is not None and span[0] <= FC_START and span[1] >= FC_END


# Hindcasts that cover the forecast period come first; the MRMS + HRRR validation is the default.
HINDCAST_NAMES = sorted(HINDCASTS, key=lambda n: (not covers_forecast(n), n != DEFAULT_HINDCAST, n))
if st.session_state.get("hindcast") not in HINDCASTS:
    st.session_state.hindcast = HINDCAST_NAMES[0]
HC_NAME = st.session_state.hindcast
HC_DIR = HINDCASTS[HC_NAME]

meta = load_meta(HC_DIR)
picks = load_picks(HC_DIR)
FC_GAUGES = set().union(*(df["gauge"].unique() for df in fc_raw.values()))
gauges = load_gauges(GAUGES_CSV.stat().st_mtime).reindex([g for g in meta["gauges"] if g in FC_GAUGES])
if gauges.empty:
    st.error(f"The gauges of the forecasts and of {HC_NAME} have nothing in common.")
    st.stop()

STRATEGIES = [s["label"] for s in meta["strategies"]]
COLORS = {s["label"]: s["color"] for s in meta["strategies"]}
CRITERION = "Sum" if "Sum" in meta["criteria"] else meta["criteria"][0]
MATCH = {n: best_match(match_reference(HC_DIR, FORECASTS[n])) for n in FC_NAMES}


def source_label(name: str) -> str:
    if name in SOURCE_LABELS:
        return SOURCE_LABELS[name][0]
    if MATCH.get(name):
        s_label, eid = MATCH[name]["column"].rsplit("|", 1)
        return f"{s_label} #{eid} forecast"
    return Path(name).stem.replace("_", " ")


def reference_label(name: str) -> str:
    if name in SOURCE_LABELS:
        return SOURCE_LABELS[name][1]
    if MATCH.get(name):
        return source_label(name).replace("forecast", "reference run")
    return f"{source_label(name)} reference"


ISSUES = [pd.Timestamp(t) for t in sorted(set().union(*(df["issue_time"].unique() for df in fc_raw.values())))]
ISSUE_KEY = "issue"
if st.session_state.get(ISSUE_KEY) not in ISSUES:
    st.session_state[ISSUE_KEY] = ISSUES[0]


def step_issue(step: int) -> None:
    i = ISSUES.index(st.session_state[ISSUE_KEY]) + step
    st.session_state[ISSUE_KEY] = ISSUES[min(max(i, 0), len(ISSUES) - 1)]


def jump_to_peak() -> None:
    """Issue time of the largest forecast at this gauge, in the first forecast shown."""
    rows = fc_raw[FC_NAMES[0]]
    rows = rows[rows["gauge"] == st.session_state.gauge]
    if not rows.empty:
        st.session_state[ISSUE_KEY] = pd.Timestamp(rows.loc[rows["q_forecast"].idxmax(), "issue_time"])


if st.session_state.get("gauge") not in gauges.index:
    st.session_state.gauge = gauges.index[0]

# Apply a click on the map before the gauge selector is drawn, so both stay in sync.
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
    st.multiselect(
        "Forecasts",
        list(FORECASTS),
        key="fc_files",
        format_func=source_label,
        help="Parquet files in ./forecasts (plus FORECAST_FILE, if set).",
    )
    st.selectbox(
        "Hindcast",
        HINDCAST_NAMES,
        key="hindcast",
        help="Folders next to the app that hold a meta.json. Those covering the forecast period come first.",
    )
    st.selectbox("Gauge", list(gauges.index), key="gauge", help="Or click a gauge on the map.")

    st.header("Issue time")
    st.select_slider(
        "Issue time (UTC cycle)",
        ISSUES,
        key=ISSUE_KEY,
        format_func=lambda t: f"{pd.Timestamp(t):%b %d %H:%M}",
        label_visibility="collapsed",
    )
    b1, b2, b3 = st.columns(3)
    b1.button("◀ 1 h", on_click=step_issue, args=(-1,), width="stretch")
    b2.button("1 h ▶", on_click=step_issue, args=(1,), width="stretch")
    b3.button(
        "Peak", on_click=jump_to_peak, width="stretch", help="Cycle with the largest first-listed forecast here."
    )
    n_earlier = st.slider(
        "Also show earlier forecasts",
        0,
        24,
        0,
        help="Overlay the forecasts issued in the hours before this one (thin lines, older = fainter).",
    )

    st.header("Plot")
    hours_before = st.slider("Hours shown before the issue time", 6, 240, 48, step=6)
    hours_after = st.slider("Hours shown after the last lead time", 0, 72, 6, step=6)
    strategies = st.multiselect("Hindcast strategies", STRATEGIES, default=STRATEGIES)
    basis = st.radio(
        "Hindcast best case ranked on",
        list(meta["bases"]),
        format_func=meta["bases"].get,
        horizontal=True,
    ) if len(meta["bases"]) > 1 else next(iter(meta["bases"]))
    show_reference = st.checkbox(
        "Show forecast reference runs",
        value=False,
        help="q_reference of each forecast file: the forecast model driven by the analysis forcing "
        "(for NWM: its analysis and assimilation run).",
    )
    show_persistence = st.checkbox("Show persistence", value=False, help="Observed value at issue time, held.")
    rescale = st.checkbox(
        "Rescale simulations to the observed mean",
        value=True,
        help="As in app.py: sim / mean(sim) × mean(obs), means over the whole hindcast period, so the plots and "
        "scores compare shape and timing, not volume. A forecast gets the factor of the hindcast its model "
        "reproduces; a forecast with no matching hindcast (e.g. NWM) is shown as published.",
    )
    with st.expander("Forecast clocks"):
        SHIFTS = {
            n: pd.Timedelta(
                hours=int(
                    st.number_input(
                        f"Shift {source_label(n)} by (h)",
                        -MAX_SHIFT_H,
                        MAX_SHIFT_H,
                        value=MATCH[n]["shift_h"] if MATCH[n] else DEFAULT_SHIFT_H.get(n, 0),
                        key=f"shift|{n}|{HC_NAME}",
                        help="Added to issue and valid times to put the forecasts on the hindcast's clock. "
                        "Detected by matching q_reference to the hindcast; otherwise the file's default "
                        "(NWM: −1 h, its time stamps mark the end of the hour).",
                    )
                )
            )
            for n in FC_NAMES
        }
    map_source = st.selectbox("Map: forecast", FC_NAMES, format_func=source_label)
    map_metric = st.selectbox(
        "Map: color gauges by",
        ["peak_ratio", "peak_specific"],
        format_func={
            "peak_ratio": "Peak forecast ÷ peak observed",
            "peak_specific": "Peak forecast per km² (m³/s/km²)",
        }.get,
    )

gauge = st.session_state.gauge
ginfo = gauges.loc[gauge]
issue_raw = pd.Timestamp(st.session_state[ISSUE_KEY])  # the cycle, as labeled in the forecast files


def prepare(name: str) -> tuple[pd.DataFrame, dict[str, float]]:
    """Forecasts of one file on the hindcast's clock (columns issue, valid) and, if asked and possible,
    rescaled with the factor of the hindcast their model reproduces. Returns the frame and the factors."""
    df = fc_raw[name].assign(issue=lambda d: d["issue_time"] + SHIFTS[name], valid=lambda d: d["valid_time"] + SHIFTS[name])
    m = MATCH[name]
    factors = {g: scale_factors(HC_DIR, g).get(m["column"], 1.0) for g in gauges.index} if rescale and m else {}
    if factors:
        k = df["gauge"].map(factors).fillna(1.0)
        df["q_forecast"] = df["q_forecast"] * k
        if "q_reference" in df:
            df["q_reference"] = df["q_reference"] * k
    return df, factors


FC = {}
FACTORS = {}
for _n in FC_NAMES:
    FC[_n], FACTORS[_n] = prepare(_n)
MAX_LEAD = max(int(df["lead_h"].max()) for df in FC.values())


def forecast_rows(name: str, g: str, cycle: pd.Timestamp) -> pd.DataFrame:
    df = FC[name]
    return df[(df["gauge"] == g) & (df["issue_time"] == cycle)]


def hindcast_column(strategy: str, g: str) -> str | None:
    eid = picks.get((strategy, g, CRITERION, basis))
    return None if eid is None else f"{strategy}|{int(eid)}"


series = load_series(HC_DIR, gauge)
if rescale:
    series = series.copy()
    for _c, _k in scale_factors(HC_DIR, gauge).items():
        series[_c] = series[_c] * _k
obs, OBS_SRC = load_observed(HC_DIR, gauge)
HOURLY = is_hourly(obs)  # observations
HC_HOURLY = is_hourly(series)  # hindcast simulations
fc_now = {n: forecast_rows(n, gauge, issue_raw) for n in FC_NAMES}

# --------------------------------------------------------------------------- header + map

st.title("Forecast tester")
st.caption(
    f"{len(ISSUES)} forecast cycles from {ISSUES[0]:%Y-%m-%d %H:%M} to {ISSUES[-1]:%Y-%m-%d %H:%M} UTC, "
    f"lead times up to {MAX_LEAD} h: "
    + "; ".join(f"**{source_label(n)}** (`forecasts/{n}`)" for n in FC_NAMES)
    + f". Hindcast from `{HC_NAME}/`"
    + (f" ({meta['period']['forcing']} forcing)." if meta.get("period", {}).get("forcing") else ".")
)
for _n in FC_NAMES:
    m = MATCH[_n]
    if m:
        s_label, eid = m["column"].rsplit("|", 1)
        st.caption(
            f"{source_label(_n)}: its reference run reproduces the hindcast **{s_label} (#{eid})** "
            f"(median difference {m['err']:.2%} at {len(m['gauges'])} gauges) once shifted by "
            f"**{m['shift_h']:+d} h**, so it is drawn on the hindcast's clock"
            + (f" (you set {SHIFTS[_n] / pd.Timedelta(hours=1):+.0f} h)." if SHIFTS[_n] != pd.Timedelta(hours=m["shift_h"]) else ".")
        )
    else:
        st.caption(
            f"{source_label(_n)}: matches no hindcast simulation, so it is not rescaled; its times are shifted "
            f"{SHIFTS[_n] / pd.Timedelta(hours=1):+.0f} h"
            + (
                " (NWM time stamps mark the end of the hour; the observations are labeled at its start)."
                if _n in DEFAULT_SHIFT_H and SHIFTS[_n] == pd.Timedelta(hours=DEFAULT_SHIFT_H[_n])
                else "."
            )
        )
if not covers_forecast(HC_NAME):
    st.warning(f"`{HC_NAME}/` does not cover the whole forecast period ({FC_START:%Y-%m-%d} to {FC_END:%Y-%m-%d}).")


def map_value(g: str) -> float:
    rows = forecast_rows(map_source, g, issue_raw)
    if rows.empty:
        return np.nan
    peak = float(rows["q_forecast"].max())
    if map_metric == "peak_specific":
        area = gauges.at[g, "usgs_area_km2"]
        return peak / area if area else np.nan
    o = load_observed(HC_DIR, g)[0]
    o = o[(o.index >= rows["valid"].min()) & (o.index <= rows["valid"].max())]
    return peak / float(o.max()) if len(o) and o.max() > 0 else np.nan


map_values = np.array([map_value(g) for g in gauges.index])
finite = map_values[np.isfinite(map_values)]
if map_metric == "peak_ratio":  # diverging around 1, on a log scale so 0.5 and 2 are equally far
    logs = np.log10(map_values)
    span = float(np.nanmax(np.abs(logs))) if finite.size else 0.3
    span = span or 0.3
    color_kw = dict(
        color=logs,
        colorscale="RdBu_r",
        cmin=-span,
        cmax=span,
        colorbar=dict(
            title=dict(text="Peak ratio", side="right"),
            thickness=14,
            tickvals=np.linspace(-span, span, 5),
            ticktext=[f"{10 ** v:.2g}" for v in np.linspace(-span, span, 5)],
        ),
    )
    metric_name = "Peak forecast ÷ peak observed"
else:
    color_kw = dict(
        color=map_values,
        colorscale="Viridis",
        cmin=float(finite.min()) if finite.size else 0,
        cmax=float(finite.max()) if finite.size else 1,
        colorbar=dict(title=dict(text="m³/s/km²", side="right"), thickness=14),
    )
    metric_name = "Peak forecast per km²"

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
        marker=dict(size=18, **color_kw),
        unselected=dict(marker=dict(opacity=1)),
        customdata=[[g, site, float(v)] for g, site, v in zip(gauges.index, gauges["site_no"], map_values)],
        hovertemplate="<b>%{customdata[0]}</b><br>USGS %{customdata[1]}<br>"
        + metric_name
        + ": %{customdata[2]:.3f}<extra></extra>",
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
    height=380,
    clickmode="event+select",
)

map_col, info_col = st.columns([3, 1])
with map_col:
    st.caption(
        f"Color: {metric_name.lower()} for the {source_label(map_source)} of the {issue_raw:%Y-%m-%d %H:%M} UTC "
        f"cycle (observed peak over the same hours). Click a gauge to select it."
    )
    st.plotly_chart(map_fig, key="map", on_select="rerun", selection_mode="points", config={"scrollZoom": True})
with info_col:
    st.subheader(gauge)
    st.markdown(
        f"**{ginfo['site_name']}**  \n"
        f"USGS [{ginfo['site_no']}](https://waterdata.usgs.gov/monitoring-location/USGS-{ginfo['site_no']}/)"
        + (f"  \nNWM reach {int(ginfo['nwm_feature_id'])}" if pd.notna(ginfo.get("nwm_feature_id")) else "")
    )
    st.metric("Drainage area (USGS)", f"{ginfo['usgs_area_km2']:.1f} km²")
    st.metric("Forecast cycle", f"{issue_raw:%b %d, %H:%M} UTC")
    if OBS_SRC:
        st.caption(
            f"Observations from `{OBS_SRC}`"
            + ("" if HC_HOURLY else "; the hindcasts here are **daily** means (the hindcast has daily data only)")
            + "."
        )
    if not HOURLY:
        st.caption(
            "Observations at this gauge are **daily**, so only the forecast values that land on a daily time "
            "stamp can be compared with them."
        )

# --------------------------------------------------------------------------- hydrograph

st.divider()
_starts = [issue_raw + SHIFTS[n] for n in FC_NAMES]
issue = min(_starts)  # on the hindcast's clock
t0 = issue - pd.Timedelta(hours=hours_before)
t1 = max(_starts) + pd.Timedelta(hours=MAX_LEAD + hours_after)
win = series[(series.index >= t0) & (series.index <= t1)]
obs_win = obs[(obs.index >= t0) & (obs.index <= t1)]

hcols = [(s, c) for s in strategies if (c := hindcast_column(s, gauge)) is not None and c in series]

log_y = st.toggle("Log scale", value=False, key="hydro_log")
hfig = go.Figure()
hfig.add_vrect(  # forecast horizon
    x0=issue, x1=max(_starts) + pd.Timedelta(hours=MAX_LEAD), fillcolor="gray", opacity=0.08, line_width=0, layer="below"
)
hfig.add_vline(x=issue, line=dict(color="black", width=1, dash="dot"))
hfig.add_annotation(
    x=issue, y=1, yref="paper", text="issue", showarrow=False, xanchor="left", yanchor="top", font=dict(size=11)
)
hfig.add_trace(
    go.Scatter(
        x=obs_win.index,
        y=obs_win,
        mode="markers",
        marker=dict(color="black", size=5 if HOURLY else 8),
        name="Observed" + ("" if HOURLY else " (daily)"),
    )
)
for s, c in hcols:
    hfig.add_trace(
        go.Scatter(
            x=win.index,
            y=win[c],
            mode="lines" if HC_HOURLY else "lines+markers",
            line=dict(color=COLORS[s], width=1.6),
            name=f"Hindcast · {s} (#{c.rsplit('|', 1)[1]})" + ("" if HC_HOURLY else " (daily)"),
        )
    )
for n in FC_NAMES:
    color = SOURCE_COLOR[n]
    if n_earlier:
        earlier = [t for t in ISSUES if issue_raw - pd.Timedelta(hours=n_earlier) <= t < issue_raw]
        for i, t in enumerate(earlier):
            rows = forecast_rows(n, gauge, t)
            hfig.add_trace(
                go.Scatter(
                    x=rows["valid"],
                    y=rows["q_forecast"],
                    mode="lines",
                    line=dict(color=color, width=1),
                    opacity=0.15 + 0.45 * (i + 1) / len(earlier),
                    name=f"{source_label(n)}: earlier cycles ({len(earlier)})",
                    legendgroup=f"earlier|{n}",
                    showlegend=i == len(earlier) - 1,
                    hovertemplate=f"cycle {t:%m-%d %H:%M}: " + "%{y:.3f}<extra></extra>",
                )
            )
    now = fc_now[n]
    if show_reference and "q_reference" in now:
        hfig.add_trace(
            go.Scatter(
                x=now["valid"],
                y=now["q_reference"],
                mode="lines",
                line=dict(color=color, width=2, dash="dash"),
                name=reference_label(n),
            )
        )
    hfig.add_trace(
        go.Scatter(
            x=now["valid"],
            y=now["q_forecast"],
            mode="lines+markers",
            line=dict(color=color, width=3),
            marker=dict(size=7, color=color, symbol=SOURCE_SYMBOL[n]),
            name=f"{source_label(n)}, cycle {issue_raw:%m-%d %H:%M}",
            customdata=now["lead_h"],
            hovertemplate="%{y:.3f} (lead %{customdata} h)",
        )
    )
if show_persistence and len(obs):
    o_issue = obs.reindex([issue]).iloc[0]
    if np.isfinite(o_issue):
        hfig.add_trace(
            go.Scatter(
                x=[issue, issue + pd.Timedelta(hours=MAX_LEAD)],
                y=[o_issue, o_issue],
                mode="lines",
                line=dict(color=PERSISTENCE_COLOR, width=2, dash="dot"),
                name="Persistence",
            )
        )
hfig.update_layout(
    height=PLOT_HEIGHT,
    margin=dict(l=10, r=10, t=30, b=10),
    title=dict(
        text=f"{gauge}: forecasts of the {issue_raw:%Y-%m-%d %H:%M} UTC cycle, with observations and hindcasts",
        font=dict(size=14),
    ),
    xaxis=dict(range=[t0, t1]),
    yaxis=dict(title="Discharge (m³/s)", type="log" if log_y else "linear"),
    legend=dict(orientation="h", yanchor="top", y=-0.12, font=dict(size=11)),
    hovermode="x unified",
)
st.plotly_chart(hfig, key="hydro")


def _scaling_note(n: str) -> str:
    if not rescale:
        return f"{source_label(n)} as published"
    if FACTORS[n]:
        return f"{source_label(n)} ×{FACTORS[n].get(gauge, 1.0):.3f} (its hindcast's factor)"
    return f"{source_label(n)} as published (no hindcast to take a factor from)"


st.caption(
    "Shaded: the forecast horizon. Times are UTC on the hindcast's clock. "
    + (
        "Hindcasts rescaled to the observed mean of the whole hindcast (sim / mean(sim) × mean(obs), as in "
        "app.py). Forecasts: "
        if rescale
        else "Hindcasts shown as simulated. Forecasts: "
    )
    + "; ".join(_scaling_note(n) for n in FC_NAMES)
    + "."
)

# --------------------------------------------------------------------------- tables

tab_now, tab_lead, tab_all, tab_heat = st.tabs(
    ["This cycle", f"{gauge}: skill by lead time", "All gauges by lead time", f"{gauge}: all cycles"]
)


def forecast_summary(now: pd.DataFrame) -> dict:
    f = now["q_forecast"].to_numpy()
    o = obs.reindex(now["valid"]).to_numpy() if len(obs) else np.full(len(now), np.nan)
    ok = np.isfinite(o) & np.isfinite(f)
    valid = now["valid"].to_numpy()
    out = {"Forecast peak (m³/s)": np.nanmax(f) if len(f) else np.nan}
    if ok.any():
        i_f = int(np.nanargmax(f))
        i_o = int(np.nanargmax(np.where(ok, o, -np.inf)))
        out.update(
            {
                "Observed peak (m³/s)": o[i_o],
                "Peak ratio": f[i_f] / o[i_o] if o[i_o] > 0 else np.nan,
                "Peak timing error (h)": (valid[i_f] - valid[i_o]) / np.timedelta64(1, "h"),
                "Volume ratio": f[ok].sum() / o[ok].sum() if o[ok].sum() > 0 else np.nan,
                "MAE (m³/s)": _mae(o[ok], f[ok]),
                "NSE": _nse(o[ok], f[ok]),
            }
        )
    return out


with tab_now:
    summary = {source_label(n): forecast_summary(fc_now[n]) for n in FC_NAMES if not fc_now[n].empty}
    if not summary:
        st.info(f"No forecast at {gauge} for the {issue_raw:%Y-%m-%d %H:%M} cycle.")
    else:
        st.dataframe(
            pd.DataFrame(summary).T.rename_axis("Forecast").reset_index().style.format(precision=3, na_rep="—"),
            hide_index=True,
        )
        st.caption(
            "Over this cycle's horizon. Peak timing error: forecast peak time − observed peak time (positive = "
            "late). Volume ratio: sum of the forecast ÷ sum of the observations (hours with both)."
        )
        cols = {}
        for n in FC_NAMES:
            now = fc_now[n].set_index("valid")
            cols[source_label(n)] = now["q_forecast"]
            if "q_reference" in now:
                cols[reference_label(n)] = now["q_reference"]
        table = pd.DataFrame(cols)
        table.insert(0, "Observed", obs.reindex(table.index))
        for s, c in hcols:
            table[f"Hindcast · {s}"] = series[c].reindex(table.index)
        table.index = table.index.strftime("%Y-%m-%d %H:%M")
        table.index.name = "Time (UTC, hindcast clock)"
        st.dataframe(table.reset_index().style.format(precision=3, na_rep="—"), hide_index=True)

with tab_lead:
    score = st.segmented_control("Score", list(SCORES), default="NSE", key="lead_score") or "NSE"
    lfig = go.Figure()
    n_obs = None
    for n in FC_NAMES:
        fc_g = FC[n][FC[n]["gauge"] == gauge]
        if fc_g.empty:
            continue
        lines = [(source_label(n), "q_forecast", "solid")]
        if "q_reference" in fc_g:
            lines.append((reference_label(n), "q_reference", "dash"))
        for name, col, dash in lines:
            sc = scores_by_lead(fc_g, obs, col, score)
            lfig.add_trace(
                go.Scatter(
                    x=sc.index,
                    y=sc.values,
                    mode="lines+markers",
                    line=dict(color=SOURCE_COLOR[n], dash=dash, width=2),
                    marker=dict(size=8, color=SOURCE_COLOR[n], symbol=SOURCE_SYMBOL[n]),
                    name=name,
                    hovertemplate="%{y:.3f}",
                )
            )
        if n_obs is None:  # persistence and counts from the first forecast's cycles
            sc = scores_by_lead(fc_g, obs, "persistence", score)
            lfig.add_trace(
                go.Scatter(
                    x=sc.index,
                    y=sc.values,
                    mode="lines+markers",
                    line=dict(color=PERSISTENCE_COLOR, dash="dot", width=2),
                    marker=dict(size=8, color=PERSISTENCE_COLOR),
                    name="Persistence",
                    hovertemplate="%{y:.3f}",
                )
            )
            n_obs = lead_table(fc_g, obs, "obs").notna().sum()
    if score == "Mean error":
        lfig.add_hline(y=0, line=dict(color="gray", dash="dot", width=1))
    lfig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=30, b=10),
        title=dict(text=f"{gauge}: {score} by lead time over all cycles", font=dict(size=14)),
        xaxis=dict(title="Lead time (h)", dtick=1 if MAX_LEAD <= 24 else None),
        yaxis=dict(title=SCORES[score][1]),
        legend=dict(orientation="h", yanchor="top", y=-0.2, font=dict(size=11)),
        hovermode="x unified",
    )
    st.plotly_chart(lfig, key="by_lead")
    st.caption(
        f"For each lead time, {score} over every cycle against the observation at its valid time. Dashed: the "
        "reference runs (same model with the analysis forcing; for NWM its analysis, which assimilates USGS "
        "data). Persistence: the observation at issue time, held."
        + (f" Observations per lead: {int(n_obs.min())} to {int(n_obs.max())}." if n_obs is not None else "")
        + ("" if HOURLY else " This gauge has daily observations, so few values per lead are scored.")
    )

with tab_all:
    score_all = st.segmented_control("Score", list(SCORES), default="NSE", key="all_score") or "NSE"
    leads = [lead for lead in TABLE_LEADS if lead <= MAX_LEAD]
    rows = {}
    for g in gauges.index:
        o_g = load_observed(HC_DIR, g)[0]
        for n in FC_NAMES:
            sc = scores_by_lead(FC[n][FC[n]["gauge"] == g], o_g, "q_forecast", score_all)
            rows[(g + ("" if is_hourly(o_g) else " (daily)"), source_label(n))] = sc.reindex(leads)
    wide = pd.DataFrame(rows).T
    wide.columns = [f"{lead} h" for lead in wide.columns]
    wide.index.names = ["Gauge", "Forecast"]
    st.dataframe(wide.reset_index().style.format(precision=3, na_rep="—"), hide_index=True)
    st.caption(f"{SCORES[score_all][1]} of each forecast at selected lead times, over all cycles.")

with tab_heat:
    h1, h2 = st.columns(2)
    heat_src = h1.selectbox("Forecast", FC_NAMES, format_func=source_label, key="heat_src")
    fc_g = FC[heat_src][FC[heat_src]["gauge"] == gauge]
    heat_opts = ["Forecast − observed"] + (["Forecast − reference"] if "q_reference" in fc_g else [])
    with h2:
        heat = st.segmented_control("Show", heat_opts, default=heat_opts[0], key="heat_what") or heat_opts[0]
    f_tab = lead_table(fc_g, obs, "q_forecast")
    other = lead_table(fc_g, obs, "obs" if heat == "Forecast − observed" else "q_reference")
    z = (f_tab - other).T  # rows: lead, columns: issue
    vals = z.to_numpy()[np.isfinite(z.to_numpy())]
    span = float(np.quantile(np.abs(vals), 0.99)) if vals.size else 1.0
    zfig = go.Figure(
        go.Heatmap(
            x=z.columns - SHIFTS[heat_src],  # label with the cycle
            y=z.index,
            z=z.to_numpy(),
            colorscale="RdBu_r",
            zmid=0,
            zmin=-(span or 1.0),
            zmax=span or 1.0,
            colorbar=dict(title=dict(text="m³/s", side="right"), thickness=14),
            hovertemplate="cycle %{x|%m-%d %H:%M}<br>lead %{y} h<br>%{z:.3f} m³/s<extra></extra>",
        )
    )
    zfig.add_vline(x=issue_raw, line=dict(color="black", width=1, dash="dot"))
    zfig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=30, b=10),
        title=dict(text=f"{gauge}: {source_label(heat_src)}, {heat.lower()} by cycle and lead time", font=dict(size=14)),
        xaxis=dict(title="Cycle (UTC)"),
        yaxis=dict(title="Lead time (h)"),
    )
    st.plotly_chart(zfig, key="heat")
    st.caption(
        "Red: forecast above, blue: forecast below. Color range clipped at the 99th percentile of |difference|. "
        "Dotted line: the selected cycle."
        + (
            " Forecast − reference shows the effect of the forecast forcing alone."
            if heat != "Forecast − observed"
            else ""
        )
    )
