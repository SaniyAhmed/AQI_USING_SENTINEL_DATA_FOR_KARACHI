"""
PHASE 3 - STEP 2b: hourly ERA5 relative humidity at the six district centroids (for Phase 4's
low-cost-sensor humidity correction, step3_qc_daily.py).

ERA5 HOURLY on Earth Engine, nearest 0.25 deg cell to each centroid; RH from 2 m temperature and dewpoint
with the same Magnus formula as step2_era5.py.

Output: data/processed/met/era5_hourly_rh.csv   (hour_utc, district_id, rh)

Run:  python phase3_features/step2b_era5_hourly_rh.py [--start 2021-12-01] [--end YYYY-MM-DD]
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "phase2_ingestion"))
import ee
import numpy as np
import pandas as pd

import config
from cache_io import atomic_csv, pipeline_lock
from gee_utils import init_ee

HOURLY = "ECMWF/ERA5/HOURLY"
OUT = config.MET_DIR / "era5_hourly_rh.csv"


def magnus(x):
    return np.exp(17.625 * x / (x + 243.04))


def fetch(point, district_id, start, end, tries=4):
    coll = ee.ImageCollection(HOURLY).filterDate(start, end).select(["temperature_2m", "dewpoint_temperature_2m"])
    for k in range(tries):
        try:
            rows = coll.getRegion(point, 27830).getInfo()
            break
        except Exception:
            if k == tries - 1:
                raise
    df = pd.DataFrame(rows[1:], columns=rows[0])
    t, td = df["temperature_2m"] - 273.15, df["dewpoint_temperature_2m"] - 273.15
    return pd.DataFrame({"hour_utc": pd.to_datetime(df["time"], unit="ms"), "district_id": district_id,
                         "rh": (100 * magnus(td) / magnus(t)).clip(0, 100).round(2)})


def main():
    start = pd.Timestamp(sys.argv[sys.argv.index("--start") + 1]) if "--start" in sys.argv else pd.Timestamp("2021-12-01")
    old = None
    if OUT.exists() and "--start" not in sys.argv:        # incremental: re-read the last few days (ERA5T can be revised)
        old = pd.read_csv(OUT, parse_dates=["hour_utc"])
        start = old["hour_utc"].max().normalize() - pd.Timedelta(days=5)
    init_ee()
    last = pd.Timestamp(ee.ImageCollection(HOURLY).aggregate_max("system:time_start").getInfo(), unit="ms") + pd.Timedelta(hours=1)
    end = min(last, pd.Timestamp(sys.argv[sys.argv.index("--end") + 1])) if "--end" in sys.argv else last
    cents = pd.read_csv(config.PROCESSED_DIR / "boundaries" / "district_centroids.csv")
    months = pd.date_range(start.normalize().replace(day=1), end, freq="MS")
    jobs = [(ee.Geometry.Point([r.centroid_lon, r.centroid_lat]), int(r.district_id),
             max(m, start).strftime("%Y-%m-%d"), min(m + pd.offsets.MonthBegin(1), end + pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M"))
            for r in cents.itertuples() for m in months]
    print(f"ERA5 hourly RH: {start.date()} -> {end}, {len(jobs)} requests")
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(lambda j: fetch(*j), jobs))
    new = pd.concat(parts)
    if old is not None:
        old = old[old["hour_utc"] < new["hour_utc"].min()]
        new = pd.concat([old, new])
    out = new.drop_duplicates(["hour_utc", "district_id"], keep="last").sort_values(["district_id", "hour_utc"])
    config.MET_DIR.mkdir(parents=True, exist_ok=True)
    atomic_csv(out, OUT, float_format="%.4g")
    print(f"Saved {OUT}: {len(out)} rows, {out['hour_utc'].min()} -> {out['hour_utc'].max()}")


if __name__ == "__main__":
    with pipeline_lock():
        main()
