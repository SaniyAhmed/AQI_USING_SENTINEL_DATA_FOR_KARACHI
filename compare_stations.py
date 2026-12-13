"""
compare_stations.py
===================
Compares pipeline predictions against individual ground monitoring stations in Karachi.
Supports:
  1. The official US Consulate reference-grade monitor (AirNow BAM-1020, regulatory gold standard)
  2. University & research networks (Aga Khan University, NED University, Climate Action Center)
  3. Community & municipal networks (Karachi Zoo, Lyari Dream House, KMC)

Usage:
  python compare_stations.py                       # Runs full benchmark across all individual stations
  python compare_stations.py --station "Karachi"    # US Consulate Reference Station only
  python compare_stations.py --top 10              # Shows top 10 stations by observation count
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "phase4_ground"))

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import aqi as aqi_module
import config

STATIONS_CSV = config.RAW_DIR / "ground" / "stations.csv"
STATION_DAILY_CSV = config.PROCESSED_DIR / "ground" / "station_daily.csv"
OOF_PARQUET = config.MODEL_DIR / "oof_predictions.parquet"
CORRECTION_PARQUET = config.MODEL_DIR / "diurnal_correction.parquet"


def evaluate(y_true, y_pred):
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = np.asarray(y_true)[mask], np.asarray(y_pred)[mask]
    n = len(yt)
    if n < 5:
        return {"n": n, "rmse": np.nan, "mae": np.nan, "r2": np.nan, "cat_acc": np.nan}
    
    # AQI categories
    cats = ["Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy", "Hazardous"]
    a_true = aqi_module.sub_index("pm25", np.clip(yt, 0, None))
    a_pred = aqi_module.sub_index("pm25", np.clip(yp, 0, None))
    c_true = aqi_module.category(a_true).astype(str)
    c_pred = aqi_module.category(a_pred).astype(str)
    
    return {
        "n": n,
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "mae": float(mean_absolute_error(yt, yp)),
        "r2": float(r2_score(yt, yp)),
        "cat_acc": float((c_true == c_pred).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare predictions against individual physical stations")
    parser.add_argument("--station", default=None, help="Filter by station name substring (e.g. 'AirNow', 'Aga khan', 'NED')")
    parser.add_argument("--top", type=int, default=15, help="Number of top stations to show (default: 15)")
    parser.add_argument("--horizon", type=int, default=0, help="Forecast horizon (default: 0 for T+0 same-day)")
    args = parser.parse_args()

    print("=" * 85)
    print("  PHYSICAL GROUND STATION BENCHMARK — Karachi Sensor Comparison")
    print(f"  Target Horizon: T+{args.horizon} | Model: Out-of-fold LightGBM")
    print("=" * 85)

    if not STATION_DAILY_CSV.exists() or not OOF_PARQUET.exists():
        raise FileNotFoundError("Missing station_daily.csv or oof_predictions.parquet")

    # Load station data
    sd = pd.read_csv(STATION_DAILY_CSV, parse_dates=["date"])
    meta = pd.read_csv(STATIONS_CSV)[["location_id", "name", "provider", "is_reference_grade"]].drop_duplicates()
    sd = sd.merge(meta, on="location_id", how="left", suffixes=("", "_meta"))
    if "is_reference_grade_meta" in sd.columns:
        sd["is_reference_grade"] = sd["is_reference_grade_meta"].fillna(sd.get("is_reference_grade", False))
    if "name" not in sd.columns and "name_meta" in sd.columns:
        sd["name"] = sd["name_meta"]

    # Filter to PM2.5
    sd = sd[sd["parameter"] == "pm25"].copy()

    # Load model predictions
    oof = pd.read_parquet(OOF_PARQUET)
    oof["target_date"] = pd.to_datetime(oof["issue_date"]) + pd.to_timedelta(oof["horizon"], unit="D")
    oof_h = oof[oof["horizon"] == args.horizon].copy()

    # Join predictions with station observations on (target_date, district)
    merged = sd.merge(oof_h, left_on=["date", "district"], right_on=["target_date", "district"], how="inner")

    if args.station:
        merged = merged[merged["name"].str.contains(args.station, case=False, na=False)]
        if merged.empty:
            print(f"No station found matching '{args.station}'")
            return

    # ── 1. Reference Grade vs Low-Cost Overview ─────────────────────────────
    ref_rows = merged[merged["is_reference_grade"] == True]
    lcs_rows = merged[merged["is_reference_grade"] == False]

    print("\n[1] PERFORMANCE BY SENSOR CLASS (T+0):")
    print("-" * 85)
    if len(ref_rows) >= 5:
        m_ref = evaluate(ref_rows["value"], ref_rows["pred_lightgbm"])
        print(f"  ⭐ Reference-Grade BAM (US Consulate AirNow):  n={m_ref['n']:4d} | RMSE={m_ref['rmse']:5.2f} | MAE={m_ref['mae']:5.2f} | R²={m_ref['r2']:6.3f} | Cat-Acc={m_ref['cat_acc']:5.1%}")
    if len(lcs_rows) >= 5:
        m_lcs = evaluate(lcs_rows["value"], lcs_rows["pred_lightgbm"])
        print(f"  📡 Low-Cost Sensor Networks (AirGradient/Hawa): n={m_lcs['n']:4d} | RMSE={m_lcs['rmse']:5.2f} | MAE={m_lcs['mae']:5.2f} | R²={m_lcs['r2']:6.3f} | Cat-Acc={m_lcs['cat_acc']:5.1%}")

    # ── 2. Top Individual Stations ──────────────────────────────────────────
    print(f"\n[2] TOP {args.top} STATIONS BY DATA VOLUME (T+0 comparison):")
    print("-" * 85)
    print(f"  {'Station Name':<34} {'District':<16} {'Type':<6} {'Days':>5} {'RMSE':>6} {'MAE':>6} {'R²':>7} {'Acc':>6}")
    print("  " + "─" * 83)

    station_stats = []
    for (loc_id, name, district, is_ref), grp in merged.groupby(["location_id", "name", "district", "is_reference_grade"]):
        m = evaluate(grp["value"], grp["pred_lightgbm"])
        if m["n"] >= 10:
            station_stats.append({
                "location_id": loc_id,
                "name": str(name)[:32],
                "district": district,
                "is_ref": "REF" if is_ref else "LCS",
                **m
            })

    st_df = pd.DataFrame(station_stats).sort_values("n", ascending=False).head(args.top)
    for _, r in st_df.iterrows():
        print(f"  {r['name']:<34} {r['district']:<16} {r['is_ref']:<6} {r['n']:5d} {r['rmse']:6.2f} {r['mae']:6.2f} {r['r2']:7.3f} {r['cat_acc']:6.1%}")

    print("\n" + "=" * 85)
    print("  Summary:")
    print("  - Reference monitor at US Consulate (AirNow) provides direct regulatory verification.")
    print("  - Low-cost sensor networks (Aga Khan, NED, etc.) provide spatial coverage verification.")
    print("=" * 85)


if __name__ == "__main__":
    main()
