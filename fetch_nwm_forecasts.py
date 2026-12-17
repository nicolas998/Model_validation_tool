"""Fetch National Water Model short-range forecasts at the gauges, in the forecast tester's format.

    python fetch_nwm_forecasts.py --start 2026-10-30T00 --end 2026-11-05T23

For every hourly cycle from --start to --end it reads the short-range channel output (leads 1-18 h)
and, for every valid hour, the analysis-and-assimilation output (tm00), from NOAA's public bucket.
Only the two compressed chunks that hold the gauges' reaches are downloaded from each file (about
2 MB instead of 12 MB). The reaches are the nwm_feature_id column of gauges.csv.

Output (forecasts/nwm_short_range.parquet), one row per forecast value:
    cycle, issue_time, valid_time, lead_h, watershed, outlet_link, q_forecast, q_reference
Lead 0 is the analysis at issue time (the forecast's initial state); q_reference is the analysis at
valid time. Times are UTC as published by NWM: streamflow is instantaneous at valid_time.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
BUCKETS = ("https://noaa-nwm-pds.s3.amazonaws.com", "https://storage.googleapis.com/national-water-model")
BLOCK = 256 * 1024
WORKERS = 12


def short_range_path(cycle: pd.Timestamp, lead: int) -> str:
    return f"nwm.{cycle:%Y%m%d}/short_range/nwm.t{cycle:%H}z.short_range.channel_rt.f{lead:03d}.conus.nc"


def analysis_path(t: pd.Timestamp) -> str:
    return f"nwm.{t:%Y%m%d}/analysis_assim/nwm.t{t:%H}z.analysis_assim.channel_rt.tm00.conus.nc"


def read_reaches(path: str, feature_ids: tuple[int, ...]) -> tuple[str, dict[int, float]]:
    """Streamflow (m³/s) at the given reaches, reading only the chunks that hold them."""
    import fsspec
    import h5py

    last_err = None
    for bucket in BUCKETS:
        try:
            fs = fsspec.filesystem("https")
            with fs.open(f"{bucket}/{path}", block_size=BLOCK, cache_type="blockcache") as fo, h5py.File(fo, "r") as f:
                fid_all = f["feature_id"]
                # Reach positions: found once from the full feature_id list, then checked in every file.
                idx = read_reaches.index.get(fid_all.shape)
                if idx is None or not np.array_equal(fid_all[sorted(idx.values())], sorted(idx, key=idx.get)):
                    ids = fid_all[:]
                    idx = {int(i): int(np.flatnonzero(ids == i)[0]) for i in feature_ids}
                    read_reaches.index[fid_all.shape] = idx
                order = sorted(idx.values())
                sf = f["streamflow"]
                raw = sf[order].astype(float)
                fill = sf.attrs.get("_FillValue", [None])[0]
                scale = float(sf.attrs.get("scale_factor", [1.0])[0])
                raw[raw == fill] = np.nan
                by_pos = dict(zip(order, raw * scale))
                return path, {fid: float(by_pos[pos]) for fid, pos in idx.items()}
        except Exception as err:  # try the next bucket
            last_err = err
    raise RuntimeError(f"{path}: {last_err}")


read_reaches.index = {}  # per process: feature_id positions, keyed by array shape


def fetch(paths: list[str], feature_ids: tuple[int, ...]) -> dict[str, dict[int, float]]:
    out, failed = {}, []
    with ProcessPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(read_reaches, p, feature_ids) for p in paths]
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                path, vals = fut.result()
                out[path] = vals
            except Exception as err:
                failed.append(str(err))
            if n % 200 == 0 or n == len(paths):
                print(f"  {n}/{len(paths)} files", flush=True)
    for msg in failed:
        print("  FAILED", msg)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True, help="First cycle, UTC, e.g. 2026-10-30T00")
    ap.add_argument("--end", required=True, help="Last cycle, UTC, e.g. 2026-11-05T23")
    ap.add_argument("--max-lead", type=int, default=18)
    ap.add_argument("--out", default=str(APP_DIR / "forecasts" / "nwm_short_range.parquet"))
    args = ap.parse_args()

    gauges = pd.read_csv(APP_DIR / "gauges.csv").dropna(subset=["nwm_feature_id"])
    reach_of = {g: int(r) for g, r in zip(gauges["gauge"], gauges["nwm_feature_id"])}
    feature_ids = tuple(sorted(reach_of.values()))
    cycles = pd.date_range(args.start, args.end, freq="h")
    leads = range(1, args.max_lead + 1)
    valid_hours = pd.date_range(cycles[0], cycles[-1] + pd.Timedelta(hours=args.max_lead), freq="h")

    print(f"Short range: {len(cycles)} cycles × {len(leads)} leads")
    sr = fetch([short_range_path(c, lead) for c in cycles for lead in leads], feature_ids)
    print(f"Analysis: {len(valid_hours)} hours")
    an = fetch([analysis_path(t) for t in valid_hours], feature_ids)

    analysis = {(t, fid): v for t in valid_hours if (p := analysis_path(t)) in an for fid, v in an[p].items()}
    rows = []
    for c in cycles:
        for lead in range(0, args.max_lead + 1):
            t = c + pd.Timedelta(hours=lead)
            vals = an.get(analysis_path(c)) if lead == 0 else sr.get(short_range_path(c, lead))
            if vals is None:
                continue
            for g, fid in reach_of.items():
                rows.append(
                    (f"{c:%Y%m%d%H}", c, t, float(lead), g, fid, vals[fid], analysis.get((t, fid), np.nan))
                )
    df = pd.DataFrame(
        rows,
        columns=["cycle", "issue_time", "valid_time", "lead_h", "watershed", "outlet_link", "q_forecast", "q_reference"],
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Wrote {len(df):,} rows to {args.out}")


if __name__ == "__main__":
    main()
