import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DATA_FILE = os.path.join(REPO_ROOT, "Data", "processed", "surrogate_training_data.csv")
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "surrogate_model")

TRACK_PATH = os.path.join(RESULTS_DIR, "irs_baseline_track.csv")
METRICS_PATH = os.path.join(RESULTS_DIR, "irs_baseline_metrics.json")
PLOT_PATH = os.path.join(RESULTS_DIR, "irs_baseline_error.png")

NAUTICAL_MILE_M = 1852.0
IRS_DRIFT_RATE_M_PER_SECOND = 0.6 * NAUTICAL_MILE_M / 3600.0


def load_validation_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    if "route_id" in df.columns:
        validation_route = os.environ.get("SURROGATE_VALIDATION_ROUTE", "JL771-SYD-NRT")
        validation_mask = df["route_id"] == validation_route
    else:
        validation_mask = df["source_file"].str.contains("heading", case=False, na=False)
    val_df = df[validation_mask].copy()
    if val_df.empty:
        val_df = df.iloc[int(len(df) * 0.8) :].copy()
    return val_df.reset_index(drop=True)


def build_irs_track(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a simple IRS-style dead-reckoning baseline.

    The baseline propagates local north/east/alt from airspeed, heading, and
    vertical speed, then adds deterministic 0.6 NM/hour horizontal drift.
    This is a benchmark track for the dashboard, not an EKF replacement.
    """
    if df["source_file"].nunique() > 1:
        tracks = [
            build_irs_track(group.reset_index(drop=True))
            for _, group in df.groupby("source_file", sort=True)
        ]
        return pd.concat(tracks, ignore_index=True)

    track = pd.DataFrame()
    track["timestamp"] = df["timestamp"]
    track["source_file"] = df["source_file"]
    track["true_north_m"] = df["delta_north_m"].astype(float).cumsum()
    track["true_east_m"] = df["delta_east_m"].astype(float).cumsum()
    track["true_alt_m"] = df["delta_alt_m"].astype(float).cumsum()

    dt = df["dt_seconds"].astype(float).clip(lower=0.0).to_numpy()
    physics_north = df["physics_delta_north_m"].astype(float).to_numpy()
    physics_east = df["physics_delta_east_m"].astype(float).to_numpy()
    physics_alt = df["physics_delta_alt_m"].astype(float).to_numpy()

    irs_north = np.empty(len(df), dtype=float)
    irs_east = np.empty(len(df), dtype=float)
    irs_alt = np.empty(len(df), dtype=float)

    irs_north[0] = track["true_north_m"].iloc[0]
    irs_east[0] = track["true_east_m"].iloc[0]
    irs_alt[0] = track["true_alt_m"].iloc[0]

    drift_north_per_second = IRS_DRIFT_RATE_M_PER_SECOND / np.sqrt(2.0)
    drift_east_per_second = IRS_DRIFT_RATE_M_PER_SECOND / np.sqrt(2.0)

    for idx in range(1, len(df)):
        step_dt = dt[idx - 1]
        irs_north[idx] = (
            irs_north[idx - 1]
            + physics_north[idx - 1]
            + drift_north_per_second * step_dt
        )
        irs_east[idx] = (
            irs_east[idx - 1]
            + physics_east[idx - 1]
            + drift_east_per_second * step_dt
        )
        irs_alt[idx] = irs_alt[idx - 1] + physics_alt[idx - 1]

    track["irs_north_m"] = irs_north
    track["irs_east_m"] = irs_east
    track["irs_alt_m"] = irs_alt
    track["horizontal_error_m"] = np.sqrt(
        (track["irs_north_m"] - track["true_north_m"]) ** 2
        + (track["irs_east_m"] - track["true_east_m"]) ** 2
    )
    track["alt_error_m"] = track["irs_alt_m"] - track["true_alt_m"]
    track["elapsed_seconds"] = dt.cumsum() - dt[0]
    return track


def compute_metrics(track: pd.DataFrame) -> dict:
    horizontal_error = track["horizontal_error_m"].to_numpy()
    alt_error = track["alt_error_m"].to_numpy()

    ten_min_mask = track["elapsed_seconds"] <= 10 * 60
    thirty_min_mask = track["elapsed_seconds"] <= 30 * 60
    ten_min_error = track.loc[ten_min_mask, "horizontal_error_m"].to_numpy()
    thirty_min_error = track.loc[thirty_min_mask, "horizontal_error_m"].to_numpy()

    return {
        "rows": int(len(track)),
        "source_files": sorted(track["source_file"].unique().tolist()),
        "drift_rate_nm_per_hour": 0.6,
        "horizontal_rmse_m": float(np.sqrt(mean_squared_error(np.zeros_like(horizontal_error), horizontal_error))),
        "horizontal_mean_error_m": float(np.mean(horizontal_error)),
        "horizontal_final_error_m": float(horizontal_error[-1]),
        "horizontal_max_error_m": float(np.max(horizontal_error)),
        "horizontal_error_10_min_m": float(ten_min_error[-1]),
        "horizontal_error_30_min_m": float(thirty_min_error[-1]),
        "altitude_rmse_m": float(np.sqrt(mean_squared_error(np.zeros_like(alt_error), alt_error))),
        "altitude_final_error_m": float(alt_error[-1]),
        "note": "IRS baseline is a dead-reckoning benchmark for dashboard comparison; it is expected to drift over time.",
    }


def plot_error(track: pd.DataFrame) -> None:
    plot_track = track[track["elapsed_seconds"] <= 30 * 60]
    plt.figure(figsize=(10, 5))
    plt.plot(plot_track["elapsed_seconds"] / 60.0, plot_track["horizontal_error_m"], label="IRS horizontal error")
    plt.xlabel("Elapsed time (minutes)")
    plt.ylabel("Position error (m)")
    plt.title("IRS dead-reckoning baseline error - first 30 minutes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=300)
    plt.close()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    val_df = load_validation_data()
    track = build_irs_track(val_df)
    metrics = compute_metrics(track)

    track.to_csv(TRACK_PATH, index=False)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    plot_error(track)

    print("IRS baseline metrics:")
    print(json.dumps(metrics, indent=2))
    print(f"Saved IRS track to: {TRACK_PATH}")
    print(f"Saved IRS metrics to: {METRICS_PATH}")
    print(f"Saved IRS error plot to: {PLOT_PATH}")


if __name__ == "__main__":
    main()
