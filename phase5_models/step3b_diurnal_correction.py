"""
PHASE 5 - STEP 3b: Diurnal Bias Correction
===========================================
Fits a per-district, per-month linear bias correction that maps the model's
24-hour-mean predictions to overpass-window (12:00-15:00 PKT) scale:

    pred_corrected = alpha[district, month] + beta[district, month] * pred_lightgbm
                     + w_blh * blh_mean + w_ws * ws_mean + w_t2m_max * t2m_max      (target-day weather)

The coefficients come from a Ridge regression (alpha=10) per district x month that conditions the
correction on the day's boundary-layer height, wind speed and maximum temperature.

Uses the OOF (out-of-fold) predictions from step2 — these are unbiased
(each row was scored by a model that never saw it during training), so
the fitted correction is honest and not overfitted.

Outputs
-------
    outputs/models/diurnal_correction.parquet
        columns: district_id, district, month, alpha, beta, w_blh, w_ws, w_t2m_max, n_samples
        (one row per district x month combination)

    outputs/models/diurnal_correction_summary.csv
        human-readable version of the same table

Run:  python phase5_models/step3b_diurnal_correction.py
      (needs step2_train_models.py to have run first)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "phase4_ground"))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import config

# ── Paths ──────────────────────────────────────────────────────────────────
OOF_PARQUET  = config.MODEL_DIR / "oof_predictions.parquet"
HOURLY_DIR   = config.RAW_DIR / "ground" / "hourly"
SENSORS_CSV  = config.RAW_DIR / "ground" / "sensors.csv"
STATIONS_CSV = config.RAW_DIR / "ground" / "stations.csv"
OUT_PARQUET  = config.MODEL_DIR / "diurnal_correction.parquet"
OUT_CSV      = config.MODEL_DIR / "diurnal_correction_summary.csv"

# Overpass window (wider = more ground readings per station-day)
OVERPASS_H_START = 12   # 12:00 PKT inclusive
OVERPASS_H_END   = 15   # 15:00 PKT exclusive  → hours [12, 13, 14]
MIN_SAMPLES      = 10   # minimum paired samples to fit a regression; use mean shift below
RIDGE_ALPHA      = 10.0
WEATHER_COLS     = ["blh_mean", "ws_mean", "t2m_max"]   # target-day ERA5 weather (GFS in live use)


def load_overpass_ground():
    """Load hourly ground PM2.5 filtered to overpass window, aggregate to district-day."""
    sensors  = pd.read_csv(SENSORS_CSV)
    stations = pd.read_csv(STATIONS_CSV)
    meta = sensors.merge(
        stations[["location_id", "district_id", "district", "is_reference_grade"]],
        on="location_id",
    )
    meta = meta[(meta["parameter"] == "pm25") & meta["district_id"].notna()]

    if meta.empty:
        raise RuntimeError("No PM2.5 sensors with a district assignment found.")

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
        h["hour_local"] = h["hour_utc"] + pd.Timedelta(hours=config.LOCAL_UTC_OFFSET_H)
        h = h[h["hour_local"].dt.hour.between(OVERPASS_H_START, OVERPASS_H_END - 1)]
        if h.empty:
            continue
        h = h[(h["value"] >= 0) & (h["value"] <= 1000) & h["value"].notna()]
        if "has_flags" in h.columns:
            h = h[~h["has_flags"].fillna(False).astype(bool)]
        h["target_date"] = h["hour_local"].dt.normalize()
        h["district_id"] = int(row.district_id)
        records.append(h[["target_date", "district_id", "value"]])
        n_found += 1

    if not records:
        raise RuntimeError("No hourly sensor files found in the overpass window.")

    print(f"  Loaded overpass data from {n_found} sensors.")
    combined = pd.concat(records, ignore_index=True)
    grp = combined.groupby(["target_date", "district_id"])["value"]
    out = grp.agg(overpass_pm25_mean="mean", overpass_n_readings="count").reset_index()
    out["target_date"] = pd.to_datetime(out["target_date"])
    return out


def main():
    print("=" * 70)
    print("  DIURNAL BIAS CORRECTION — Fitting correction table")
    print(f"  Overpass window: {OVERPASS_H_START:02d}:00 – {OVERPASS_H_END:02d}:00 PKT")
    print("=" * 70)

    # ── Load OOF predictions ───────────────────────────────────────────────
    print("\n[1/3] Loading OOF predictions …")
    if not OOF_PARQUET.exists():
        raise FileNotFoundError(f"OOF predictions not found at {OOF_PARQUET}\n"
                                "Run phase5_models/step2_train_models.py first.")
    oof = pd.read_parquet(OOF_PARQUET)

    if "target_date" not in oof.columns:
        oof["target_date"] = (pd.to_datetime(oof["issue_date"])
                              + pd.to_timedelta(oof["horizon"], unit="D"))
    else:
        oof["target_date"] = pd.to_datetime(oof["target_date"])

    if "district_id" not in oof.columns:
        name_to_id = {name: did for _, (did, name) in config.DISTRICTS.items()}
        oof["district_id"] = oof["district"].map(name_to_id)

    print(f"  {len(oof)} OOF rows loaded.")

    # ── Load overpass-window ground data ───────────────────────────────────
    print("\n[2/3] Loading overpass-window ground PM2.5 …")
    overpass = load_overpass_ground()
    print(f"  {len(overpass)} district-day readings in the overpass window.")

    # ── Join and fit correction ────────────────────────────────────────────
    print("\n[3/3] Fitting per-district × per-month correction …")
    joined = oof.merge(overpass, on=["target_date", "district_id"], how="inner")
    met = pd.read_csv(config.MET_DIR / "era5_daily.csv", parse_dates=["date"])[["date", "district_id"] + WEATHER_COLS]
    joined = joined.merge(met.rename(columns={"date": "target_date"}), on=["target_date", "district_id"], how="inner")
    joined["month"] = joined["target_date"].dt.month

    print(f"\n  Joined pairs: {len(joined)} rows across "
          f"{joined['district_id'].nunique()} districts")

    rows = []
    for (did, month), grp in joined.groupby(["district_id", "month"]):
        district_name = grp["district"].iloc[0] if "district" in grp.columns else str(did)
        pred = grp["pred_lightgbm"].values
        truth = grp["overpass_pm25_mean"].values
        X = grp[["pred_lightgbm"] + WEATHER_COLS].values
        mask = np.isfinite(X).all(axis=1) & np.isfinite(truth)
        n = int(mask.sum())
        w = [0.0, 0.0, 0.0]

        if n >= MIN_SAMPLES:
            model = Ridge(alpha=RIDGE_ALPHA).fit(X[mask], truth[mask])
            alpha = float(model.intercept_)
            beta  = float(model.coef_[0])
            w     = [float(c) for c in model.coef_[1:]]
            method = "ridge_weather"
        else:
            # Fallback: simple additive shift (mean difference)
            alpha  = float(np.nanmean(truth[mask] - pred[mask])) if n > 0 else 0.0
            beta   = 1.0
            method = "mean_shift_fallback"

        rows.append({
            "district_id": did,
            "district":    district_name,
            "month":       month,
            "alpha":       round(alpha, 4),
            "beta":        round(beta, 4),
            "w_blh":       round(w[0], 6),
            "w_ws":        round(w[1], 6),
            "w_t2m_max":   round(w[2], 6),
            "n_samples":   n,
            "method":      method,
        })
        bar = "█" * min(n // 5, 20)
        print(f"  {district_name:<22} month={month:02d}  "
              f"α={alpha:+7.2f}  β={beta:.3f}  n={n:4d} {bar}  [{method}]")

    correction = pd.DataFrame(rows)

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    correction.to_parquet(OUT_PARQUET, index=False)
    correction.to_csv(OUT_CSV, index=False)

    print(f"\n  Saved → {OUT_PARQUET}")
    print(f"  Saved → {OUT_CSV}")

    # ── Quick validation ───────────────────────────────────────────────────
    print("\n  Per-district summary (mean α / β across months):")
    summary = correction.groupby("district")[["alpha", "beta", "n_samples"]].mean().round(3)
    print(summary.to_string())
    print("\n  Interpretation:")
    print("    alpha < 0  → model over-predicts midday PM2.5 (expected: daytime is cleaner)")
    print("    beta  < 1  → model over-responds to variance (compressed correction)")
    print("    beta  > 1  → model under-responds to variance (amplified correction)")

    print("\n" + "=" * 70)
    print("  Done. Apply correction at inference / benchmark time.")
    print("  pred_corrected = alpha + beta * pred_lightgbm + w_blh*blh_mean + w_ws*ws_mean + w_t2m_max*t2m_max   (clipped >= 0)")
    print("=" * 70)


if __name__ == "__main__":
    main()
