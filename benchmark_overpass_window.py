"""
benchmark_overpass_window.py
============================
Benchmarks the pipeline's satellite-derived AQI predictions against
ground-sensor measurements collected during the Sentinel-5P overpass window
(13:00 – 14:00 PKT = 08:00 – 09:00 UTC), which is the physically correct
comparison window for TROPOMI over Karachi (~67°E).

Usage
-----
    python benchmark_overpass_window.py                 # auto-detects data paths
    python benchmark_overpass_window.py --help

What it does
------------
1. Loads the out-of-fold model predictions produced by Phase 5
   (outputs/models/oof_predictions.parquet) which contain:
       pm25_target   – 24-hour district mean (ground truth used for training)
       pred_lightgbm / pred_xgboost / pred_persistence  – model outputs (µg/m³)

2. Loads the raw hourly ground data and filters to the overpass window
   (13:00–14:00 PKT local time), then aggregates to a district-day mean
   for that one-hour window.

3. Joins overpass-window ground values to the model predictions on
   (target_date, district_id).

4. Reports MAE, RMSE, R² at three levels:
       (a) concentration  – µg/m³ vs overpass-window ground PM2.5
       (b) AQI sub-index  – using the same EPA 2024 piecewise formula as Phase 4
       (c) AQI category   – 6-class accuracy and macro-F1

5. Prints a side-by-side comparison of the 24-hour target vs overpass-window
   mean (this quantifies the diurnal bias introduced by using 24-h means
   as the proxy for the overpass window).

Dependencies: pandas, numpy, scikit-learn  (all already in requirements.txt)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------------------
# Paths (resolved relative to this file so the script can be run from anywhere)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase4_ground"))

import config
import aqi as aqi_module  # phase4_ground/aqi.py – the shared EPA 2024 formula

HOURLY_DIR = config.RAW_DIR / "ground" / "hourly"
STATIONS_CSV = config.RAW_DIR / "ground" / "stations.csv"
SENSORS_CSV = config.RAW_DIR / "ground" / "sensors.csv"
OOF_PARQUET = config.MODEL_DIR / "oof_predictions.parquet"
CORRECTION_PARQUET = config.MODEL_DIR / "diurnal_correction.parquet"

# Sentinel-5P TROPOMI overpass window over Karachi in LOCAL time (PKT = UTC+5).
# The equatorial crossing time is ~13:30 local; we use a 3-hour window (12-15 PKT)
# to maximise ground readings per station-day while remaining centred on the overpass.
OVERPASS_LOCAL_START_H = 12   # 12:00 PKT inclusive  (was 13)
OVERPASS_LOCAL_END_H = 15     # 15:00 PKT exclusive  → hours [12, 13, 14]  (was 14)

# Minimum number of valid sensor readings in the window per station-day.
# Window is now 3 hours so we require at least 2 readings for a reliable mean.
MIN_READINGS_IN_WINDOW = 2

PARAMETER = "pm25"
LOCAL_UTC_OFFSET_H = config.LOCAL_UTC_OFFSET_H   # 5 for Karachi


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def to_aqi(pm25_array):
    """Apply the shared EPA 2024 piecewise formula to an array of µg/m³."""
    return aqi_module.sub_index("pm25", np.asarray(pm25_array, dtype=float))


def metrics(y_true, y_pred, label=""):
    """Return dict of RMSE, MAE, R² for two aligned arrays (NaN-safe)."""
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = np.asarray(y_true)[mask], np.asarray(y_pred)[mask]
    n = len(yt)
    if n < 2:
        return {"n": n, "rmse": float("nan"), "mae": float("nan"), "r2": float("nan")}
    return {
        "label": label,
        "n": n,
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "mae": float(mean_absolute_error(yt, yp)),
        "r2": float(r2_score(yt, yp)),
    }


def aqi_metrics(y_true_conc, y_pred_conc, label=""):
    """Return dict of AQI-MAE, category accuracy, macro-F1."""
    mask = np.isfinite(y_true_conc) & np.isfinite(y_pred_conc)
    yt, yp = np.asarray(y_true_conc)[mask], np.asarray(y_pred_conc)[mask]
    n = len(yt)
    if n < 2:
        return {"label": label, "n": n, "aqi_mae": float("nan"),
                "aqi_category_accuracy": float("nan"), "aqi_category_f1_macro": float("nan")}
    a_true, a_pred = to_aqi(yt), to_aqi(yp)
    cats = ["Good", "Moderate", "Unhealthy for Sensitive Groups",
            "Unhealthy", "Very Unhealthy", "Hazardous"]
    c_true = aqi_module.category(a_true).astype(str)
    c_pred = aqi_module.category(a_pred).astype(str)
    return {
        "label": label,
        "n": n,
        "aqi_mae": float(mean_absolute_error(a_true, a_pred)),
        "aqi_category_accuracy": float((c_true == c_pred).mean()),
        "aqi_category_f1_macro": float(
            f1_score(c_true, c_pred, labels=cats, average="macro", zero_division=0)
        ),
    }


def print_metrics_block(title, conc_rows, aqi_rows):
    sep = "─" * 80
    print(f"\n{sep}\n  {title}\n{sep}")
    hdr = f"  {'Model':<26}  {'RMSE':>7}  {'MAE':>7}  {'R²':>7}  {'AQI-MAE':>8}  {'Cat-Acc':>8}  {'F1-mac':>7}  {'n':>5}"
    print(hdr)
    print("  " + "─" * 76)
    for c, a in zip(conc_rows, aqi_rows):
        print(f"  {c['label']:<26}  {c['rmse']:7.2f}  {c['mae']:7.2f}  {c['r2']:7.3f}"
              f"  {a['aqi_mae']:8.2f}  {a['aqi_category_accuracy']:8.1%}  {a['aqi_category_f1_macro']:7.3f}  {c['n']:>5}")


# ---------------------------------------------------------------------------
# Step 1 – Load overpass-window ground data
# ---------------------------------------------------------------------------
def load_overpass_ground():
    """
    Read each hourly sensor parquet, filter to 13:00–14:00 PKT,
    aggregate to a district-day mean (overpass window).

    Returns a DataFrame with columns:
        target_date, district_id, overpass_pm25_mean, overpass_n_readings
    """
    if not SENSORS_CSV.exists() or not STATIONS_CSV.exists():
        raise FileNotFoundError(
            f"Sensor/station metadata not found.\n"
            f"  Expected: {SENSORS_CSV}\n           {STATIONS_CSV}\n"
            f"Make sure Phase 4 step 1 & 2 have run."
        )

    sensors = pd.read_csv(SENSORS_CSV)
    stations = pd.read_csv(STATIONS_CSV)
    meta = sensors.merge(
        stations[["location_id", "district_id", "district", "is_reference_grade"]],
        on="location_id",
    )
    meta = meta[(meta["parameter"] == PARAMETER) & meta["district_id"].notna()]
    if meta.empty:
        raise RuntimeError("No PM2.5 sensors with a district assignment found in metadata.")

    records = []
    n_found = 0
    for row in meta.itertuples():
        path = HOURLY_DIR / f"sensor_{row.sensor_id}.parquet"
        if not path.exists():
            continue
        h = pd.read_parquet(path)
        if h.empty or "hour_utc" not in h.columns:
            continue
        h = h.copy()
        # Convert UTC → local (PKT = UTC+5)
        h["hour_local"] = h["hour_utc"] + pd.Timedelta(hours=LOCAL_UTC_OFFSET_H)
        # Keep only the overpass window hours
        h = h[h["hour_local"].dt.hour.between(OVERPASS_LOCAL_START_H, OVERPASS_LOCAL_END_H - 1)]
        if h.empty:
            continue
        # Basic QC: drop negatives and physically impossible values
        h = h[(h["value"] >= 0) & (h["value"] <= 1000) & h["value"].notna()]
        if "has_flags" in h.columns:
            h = h[~h["has_flags"].fillna(False).astype(bool)]
        h["target_date"] = h["hour_local"].dt.normalize()
        h["district_id"] = int(row.district_id)
        records.append(h[["target_date", "district_id", "value"]])
        n_found += 1

    if not records:
        raise RuntimeError(
            "No hourly sensor files found. "
            "Either Phase 4 step 2 has not run yet, or no sensors have data in the overpass window.\n"
            f"  Expected files like: {HOURLY_DIR}/sensor_*.parquet"
        )

    print(f"  Loaded overpass-window data from {n_found} sensors.")
    combined = pd.concat(records, ignore_index=True)
    # District-day mean during the overpass window
    grp = combined.groupby(["target_date", "district_id"])["value"]
    out = grp.agg(overpass_pm25_mean="mean", overpass_n_readings="count").reset_index()
    out = out[out["overpass_n_readings"] >= MIN_READINGS_IN_WINDOW]
    out["target_date"] = pd.to_datetime(out["target_date"])
    return out


# ---------------------------------------------------------------------------
# Step 2 – Load model predictions
# ---------------------------------------------------------------------------
def load_predictions():
    if not OOF_PARQUET.exists():
        raise FileNotFoundError(
            f"OOF predictions not found at {OOF_PARQUET}.\n"
            "Run Phase 5 step 2 (step2_train_models.py) first."
        )
    oof = pd.read_parquet(OOF_PARQUET)
    # Reconstruct target_date if missing (issue_date + horizon)
    if "target_date" not in oof.columns:
        oof["target_date"] = pd.to_datetime(oof["issue_date"]) + pd.to_timedelta(
            oof["horizon"], unit="D"
        )
    else:
        oof["target_date"] = pd.to_datetime(oof["target_date"])
    # Need district_id for the join; derive from district name if absent
    if "district_id" not in oof.columns:
        name_to_id = {v: k for k, v in config.DISTRICTS.values()}  # name → id
        oof["district_id"] = oof["district"].map(name_to_id)
    return oof


# ---------------------------------------------------------------------------
# Step 3 – Join and report
# ---------------------------------------------------------------------------
def apply_diurnal_correction(df, correction):
    """
    Apply the per-district x per-month linear correction to pred_lightgbm and
    pred_xgboost, adding pred_lgbm_corrected / pred_xgb_corrected columns.
    For district-month pairs with no correction row, falls back to pred_lightgbm.
    """
    df = df.copy()
    df["month"] = df["target_date"].dt.month
    df = df.merge(correction[["district_id", "month", "alpha", "beta"]],
                  on=["district_id", "month"], how="left")
    df["alpha"] = df["alpha"].fillna(0.0)
    df["beta"]  = df["beta"].fillna(1.0)
    df["pred_lgbm_corrected"] = (df["alpha"] + df["beta"] * df["pred_lightgbm"]).clip(lower=0)
    df["pred_xgb_corrected"]  = (df["alpha"] + df["beta"] * df["pred_xgboost"]).clip(lower=0)
    df = df.drop(columns=["alpha", "beta", "month"])
    return df


def run_benchmark(oof, overpass, correction=None):
    joined = oof.merge(overpass, on=["target_date", "district_id"], how="inner")
    if joined.empty:
        print(
            "\n[WARNING] The join between model predictions and overpass-window ground data\n"
            "          returned ZERO rows. Possible reasons:\n"
            "          1. No hourly data files in the overpass window.\n"
            "          2. The district_id column is missing or mismatched.\n"
            "          3. The date ranges do not overlap.\n"
            "Falling back to 24-hour ground mean comparison (pm25_target)."
        )
        joined = oof.copy()
        joined["overpass_pm25_mean"] = joined["pm25_target"]
        joined["overpass_n_readings"] = np.nan
        joined["fallback_mode"] = True
    else:
        joined["fallback_mode"] = False

    # Apply diurnal correction if the table was loaded
    if correction is not None:
        joined = apply_diurnal_correction(joined, correction)
        print("  [+] Diurnal bias correction applied (pred_lgbm_corrected / pred_xgb_corrected)")

    ground_col = "overpass_pm25_mean"
    model_cols = {
        "LightGBM (T+h OOF)\u00b9": "pred_lightgbm",
        "XGBoost  (T+h OOF)\u00b9": "pred_xgboost",
        "Persistence baseline": "pred_persistence",
    }
    # Add corrected columns if correction was applied
    if correction is not None:
        model_cols["\u2714 LightGBM + DiurnalCorr"] = "pred_lgbm_corrected"
        model_cols["\u2714 XGBoost  + DiurnalCorr"] = "pred_xgb_corrected"
    # Keep only rows where the ground reference is available
    valid = joined[joined[ground_col].notna()].copy()
    print(f"\n  Rows with both a prediction and an overpass-window ground reading: {len(valid)}")
    print(f"  Date range: {valid['target_date'].min().date()} → {valid['target_date'].max().date()}")
    if not joined["fallback_mode"].all():
        print(f"  Districts represented: {sorted(valid['district'].unique())}")
        print(f"  Median readings per station-day in window: "
              f"{valid['overpass_n_readings'].median():.0f}")

    # ── Diurnal bias table ──────────────────────────────────────────────────
    if "pm25_target" in valid.columns and not joined["fallback_mode"].all():
        both = valid.dropna(subset=["pm25_target"])
        if len(both) > 0:
            diff = both["overpass_pm25_mean"] - both["pm25_target"]
            print(f"\n  DIURNAL BIAS (overpass window vs 24-h daily mean):")
            print(f"    mean  difference : {diff.mean():+.2f} µg/m³")
            print(f"    median difference : {diff.median():+.2f} µg/m³")
            print(f"    std of difference : {diff.std():.2f} µg/m³")
            print(f"    (positive = overpass window is MORE polluted than the daily mean)")

    # ── Concentration metrics ──────────────────────────────────────────────
    conc_rows, aqi_rows = [], []
    for label, col in model_cols.items():
        if col not in valid.columns:
            continue
        c = metrics(valid[ground_col], valid[col], label=label)
        a = aqi_metrics(valid[ground_col], valid[col], label=label)
        conc_rows.append(c); aqi_rows.append(a)

    print_metrics_block(
        "OVERALL – All horizons combined (overpass-window ground reference)",
        conc_rows, aqi_rows
    )

    # ── Per-horizon breakdown ──────────────────────────────────────────────
    for h in sorted(valid["horizon"].unique()):
        sub = valid[valid["horizon"] == h]
        c_rows, a_rows = [], []
        for label, col in model_cols.items():
            if col not in sub.columns:
                continue
            c_rows.append(metrics(sub[ground_col], sub[col], label=label))
            a_rows.append(aqi_metrics(sub[ground_col], sub[col], label=label))
        print_metrics_block(f"Horizon T+{h} only", c_rows, a_rows)

    # ── Per-district breakdown ─────────────────────────────────────────────
    print(f"\n{'─'*80}\n  PER-DISTRICT OVERVIEW (best ML model, overpass-window reference)\n{'─'*80}")
    best_col = "pred_lightgbm" if "pred_lightgbm" in valid.columns else "pred_xgboost"
    for d in sorted(valid["district"].unique()):
        sub = valid[valid["district"] == d].dropna(subset=[ground_col, best_col])
        if len(sub) < 5:
            print(f"  {d}: only {len(sub)} rows – skipped")
            continue
        c = metrics(sub[ground_col], sub[best_col])
        a = aqi_metrics(sub[ground_col], sub[best_col])
        print(f"  {d:<30}  n={c['n']:>4}  RMSE={c['rmse']:6.2f}  MAE={c['mae']:6.2f}"
              f"  R²={c['r2']:6.3f}  AQI-MAE={a['aqi_mae']:6.2f}  Cat-Acc={a['aqi_category_accuracy']:5.1%}")

    return joined


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark Sentinel-5P AQI predictions against overpass-window ground measurements "
            "(13:00–14:00 PKT). Computes MAE, RMSE, R² at concentration and AQI level."
        )
    )
    parser.parse_args()

    print("=" * 80)
    print("  AQI BENCHMARK  –  Overpass-Window Ground Comparison")
    print(f"  Overpass window: {OVERPASS_LOCAL_START_H:02d}:00 – {OVERPASS_LOCAL_END_H:02d}:00 PKT "
          f"(UTC+{LOCAL_UTC_OFFSET_H})")
    print("=" * 80)

    # Load ground reference
    print("\n[1/4] Loading overpass-window ground PM2.5 …")
    try:
        overpass = load_overpass_ground()
        print(f"      {len(overpass)} district-day readings found in the overpass window.")
    except (FileNotFoundError, RuntimeError) as e:
        print(f"\n[WARNING] Could not load hourly data: {e}")
        print("          Falling back to 24-hour daily mean (pm25_target from Phase 4).")
        overpass = None

    # Load model predictions
    print("\n[2/4] Loading out-of-fold model predictions …")
    oof = load_predictions()
    print(f"      {len(oof)} prediction rows loaded.")

    if overpass is None:
        # Synthetic fallback: use the 24-h daily mean as the ground reference
        overpass = oof[["target_date", "district_id", "pm25_target"]].copy()
        overpass = overpass.rename(columns={"pm25_target": "overpass_pm25_mean"})
        overpass["overpass_n_readings"] = np.nan
        overpass = overpass.dropna(subset=["overpass_pm25_mean"])

    # Load diurnal correction table (optional)
    print("\n[3/4] Loading diurnal bias correction …")
    if CORRECTION_PARQUET.exists():
        correction = pd.read_parquet(CORRECTION_PARQUET)
        print(f"      Correction table loaded: {len(correction)} district x month entries.")
    else:
        correction = None
        print("      No correction table found — run phase5_models/step3b_diurnal_correction.py")
        print("      to generate it. Running benchmark without correction.")

    # Run benchmark
    print("\n[4/4] Computing metrics …")
    run_benchmark(oof, overpass, correction=correction)

    print("\n" + "=" * 80)
    print("  Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()
