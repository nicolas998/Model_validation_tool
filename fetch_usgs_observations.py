"""Fetch hourly USGS discharge at the gauges into observations/<gauge>.csv.

    python fetch_usgs_observations.py                     # 2017-01-01 to now, every gauge in gauges.csv
    python fetch_usgs_observations.py --start 2024-01-01 --gauges Turkey CraneCreek

Reads the instantaneous values (every 15 minutes) of USGS NWIS and averages them by hour, the way
the hourly observations of the hindcasts were built: the mean of the readings in [t, t + 1 h),
labeled t, UTC, in m³/s. The current, incomplete hour is left out.

At tidally affected gauges (TIDALLY_FILTERED) the raw discharge (parameter 00060) follows the tide,
so `observed` is the USGS tidally filtered discharge (parameter 72137, published hourly) and the
raw hourly mean is kept as `observed_raw`. Elsewhere `observed` is the hourly mean of 00060.
The forecast tester reads these files in place of the hindcast's observations.
"""

import argparse
import io
import time
from pathlib import Path

import pandas as pd
import requests

APP_DIR = Path(__file__).resolve().parent
OUT_DIR = APP_DIR / "observations"
IV_URL = "https://nwis.waterservices.usgs.gov/nwis/iv/"
CFS_TO_CMS = 0.0283168
TZ_OFFSET_H = {"EST": 5, "EDT": 4, "UTC": 0}
TIDALLY_FILTERED = {"02250030"}  # Turkey Creek at Palm Bay
RETRIES = 8


def fetch_iv(site: str, params: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Instantaneous values (m³/s) of the given parameters, one column per parameter, UTC index."""
    frames = []
    for y0 in pd.date_range(start.normalize().replace(month=1, day=1), end, freq="YS"):
        a, b = max(y0, start), min(y0 + pd.DateOffset(years=1), end)
        query = {
            "format": "rdb",
            "sites": site,
            "parameterCd": ",".join(params),
            "startDT": f"{a:%Y-%m-%dT%H:%M}Z",
            "endDT": f"{b:%Y-%m-%dT%H:%M}Z",
        }
        for attempt in range(RETRIES):  # NWIS answers 503 now and then
            # Built by hand: NWIS answers 503 when the comma between parameter codes is encoded (%2C).
            r = requests.get(IV_URL + "?" + "&".join(f"{k}={v}" for k, v in query.items()), timeout=600)
            if r.status_code < 500 or attempt == RETRIES - 1:
                break
            time.sleep(30 * (attempt + 1))
        r.raise_for_status()
        lines = [ln for ln in r.text.splitlines() if not ln.startswith("#")]
        if len(lines) < 3:
            continue
        d = pd.read_csv(io.StringIO("\n".join([lines[0], *lines[2:]])), sep="\t", dtype=str)
        off = d["tz_cd"].map(TZ_OFFSET_H)
        if off.isna().any():
            raise ValueError(f"{site}: unknown time zones {set(d.loc[off.isna(), 'tz_cd'])}")
        t = pd.to_datetime(d["datetime"]) + pd.to_timedelta(off, unit="h")
        cols = {}
        for p in params:
            match = [c for c in d.columns if c.endswith(f"_{p}")]
            if match:
                cols[p] = pd.to_numeric(d[match[0]], errors="coerce").to_numpy() * CFS_TO_CMS
        frames.append(pd.DataFrame(cols, index=pd.DatetimeIndex(t, name="time_utc")))
        print(f"  {site} {a:%Y-%m-%d} to {b:%Y-%m-%d}: {len(d):,} readings", flush=True)
    if not frames:
        return pd.DataFrame(columns=params)
    df = pd.concat(frames)
    return df[~df.index.duplicated()].sort_index()


def hourly(s: pd.Series) -> pd.Series:
    return s.dropna().resample("1h", label="left", closed="left").mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2017-01-01", help="UTC, e.g. 2017-01-01")
    ap.add_argument("--end", default=None, help="UTC; default: now")
    ap.add_argument("--gauges", nargs="*", help="Gauge names from gauges.csv; default: all")
    args = ap.parse_args()

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.now(tz="UTC").tz_localize(None)
    last_full_hour = end.floor("h") - pd.Timedelta(hours=1)
    gauges = pd.read_csv(APP_DIR / "gauges.csv", dtype={"site_no": str}).set_index("gauge")
    if args.gauges:
        gauges = gauges.loc[args.gauges]
    OUT_DIR.mkdir(exist_ok=True)

    for g, site in gauges["site_no"].items():
        filtered = site in TIDALLY_FILTERED
        iv = fetch_iv(site, ["00060", "72137"] if filtered else ["00060"], start, end)
        raw = hourly(iv["00060"]) if "00060" in iv else pd.Series(dtype=float)
        if filtered:
            out = pd.DataFrame({"observed": hourly(iv["72137"]) if "72137" in iv else pd.Series(dtype=float),
                                "observed_raw": raw})
        else:
            out = pd.DataFrame({"observed": raw})
        out = out[(out.index >= start) & (out.index <= last_full_hour)].dropna(how="all").round(4)
        out.index.name = "time_utc"
        path = OUT_DIR / f"{g}.csv"
        out.to_csv(path, date_format="%Y-%m-%d %H:%M")
        print(f"{g} (USGS {site}): {out['observed'].notna().sum():,} hours, "
              f"{out.index.min():%Y-%m-%d %H:%M} to {out.index.max():%Y-%m-%d %H:%M} UTC -> {path.name}")


if __name__ == "__main__":
    main()
