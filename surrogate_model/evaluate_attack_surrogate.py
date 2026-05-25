import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

R_EARTH_M = 6371000.0
MAX_TIMESTEP_SECONDS = 2.0
MAX_HORIZONTAL_SPEED_MS = 350.0
MAX_ABS_ALTITUDE_DELTA_M = 25.0
MAX_PHYSICS_LABEL_HORIZONTAL_ERROR_M = 25.0

DOWNLOADS_DIR = Path.home() / "Downloads"
RESULTS_PATH = Path("results") / "surrogate_model" / "attack_surrogate_metrics.json"

TARGET_COLUMNS = ["delta_north_m", "delta_east_m", "delta_alt_m"]
PREDICTION_COLUMNS = ["pred_delta_north_m", "pred_delta_east_m", "pred_delta_alt_m"]
SPOOFED_TARGET_COLUMNS = ["spoof_delta_north_m", "spoof_delta_east_m", "spoof_delta_alt_m"]


def route_from_name(filename: str) -> str:
    return filename.split("-B747-")[0]


def attack_from_name(filename: str) -> str:
    if "attack1" in filename:
        return "gradual_drift"
    if "attack2" in filename:
        return "step_jump"
    if "attack3" in filename:
        return "multi_axis"
    return "unknown"


def calculate_deltas(lat_deg: np.ndarray, lon_deg: np.ndarray, alt_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat_rad = np.deg2rad(lat_deg)
    lon_rad = np.unwrap(np.deg2rad(lon_deg))
    next_lat = np.roll(lat_rad, -1)
    next_lon = np.roll(lon_rad, -1)
    midpoint_lat = (lat_rad + next_lat) / 2.0

    delta_north_m = (next_lat - lat_rad) * R_EARTH_M
    delta_east_m = (next_lon - lon_rad) * R_EARTH_M * np.cos(midpoint_lat)
    delta_alt_m = np.roll(alt_m, -1) - alt_m

    return delta_north_m, delta_east_m, delta_alt_m


def load_attack_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    dt_seconds = pd.to_datetime(df["timestamp"], errors="coerce").diff().dt.total_seconds().shift(-1).fillna(0.0).to_numpy()

    true_lat_deg = df["latitude"].to_numpy(dtype=float) - df["spoof_lat_offset_deg"].to_numpy(dtype=float)
    true_lon_deg = df["longitude"].to_numpy(dtype=float) - df["spoof_lon_offset_deg"].to_numpy(dtype=float)
    true_alt_m = df["altitude_m"].to_numpy(dtype=float) - df["spoof_alt_offset_m"].to_numpy(dtype=float)

    spoof_lat_deg = df["latitude"].to_numpy(dtype=float)
    spoof_lon_deg = df["longitude"].to_numpy(dtype=float)
    spoof_alt_m = df["altitude_m"].to_numpy(dtype=float)

    delta_north_m, delta_east_m, delta_alt_m = calculate_deltas(true_lat_deg, true_lon_deg, true_alt_m)
    spoof_delta_north_m, spoof_delta_east_m, spoof_delta_alt_m = calculate_deltas(spoof_lat_deg, spoof_lon_deg, spoof_alt_m)

    heading_rad = np.deg2rad(df["heading_deg"].to_numpy(dtype=float))
    pred_delta_north_m = df["ground_speed_ms"].to_numpy(dtype=float) * np.cos(heading_rad) * dt_seconds
    pred_delta_east_m = df["ground_speed_ms"].to_numpy(dtype=float) * np.sin(heading_rad) * dt_seconds
    pred_delta_alt_m = df["vertical_speed_ms"].to_numpy(dtype=float) * dt_seconds

    out = pd.DataFrame(
        {
            "source_file": path.name,
            "route_id": route_from_name(path.name),
            "attack_type": attack_from_name(path.name),
            "spoofing_active": df["spoofing_active"].astype(bool).to_numpy(),
            "dt_seconds": dt_seconds,
            "delta_north_m": delta_north_m,
            "delta_east_m": delta_east_m,
            "delta_alt_m": delta_alt_m,
            "spoof_delta_north_m": spoof_delta_north_m,
            "spoof_delta_east_m": spoof_delta_east_m,
            "spoof_delta_alt_m": spoof_delta_alt_m,
            "pred_delta_north_m": pred_delta_north_m,
            "pred_delta_east_m": pred_delta_east_m,
            "pred_delta_alt_m": pred_delta_alt_m,
        }
    ).iloc[:-1]

    horizontal_speed_label_ms = (
        np.sqrt(out["delta_north_m"] ** 2 + out["delta_east_m"] ** 2)
        / out["dt_seconds"].clip(lower=1e-9)
    )
    physics_label_horizontal_error_m = np.sqrt(
        (out["delta_north_m"] - out["pred_delta_north_m"]) ** 2
        + (out["delta_east_m"] - out["pred_delta_east_m"]) ** 2
    )

    out["horizontal_speed_label_ms"] = horizontal_speed_label_ms
    out["physics_label_horizontal_error_m"] = physics_label_horizontal_error_m
    out["basic_valid"] = (
        out["dt_seconds"].gt(0.0)
        & out["dt_seconds"].le(MAX_TIMESTEP_SECONDS)
        & out["horizontal_speed_label_ms"].le(MAX_HORIZONTAL_SPEED_MS)
        & out["delta_alt_m"].abs().le(MAX_ABS_ALTITUDE_DELTA_M)
    )
    out["cleaned_valid"] = (
        out["basic_valid"]
        & out["physics_label_horizontal_error_m"].le(MAX_PHYSICS_LABEL_HORIZONTAL_ERROR_M)
    )

    return out


def calculate_metrics(df: pd.DataFrame, target_columns: list[str] = TARGET_COLUMNS) -> dict:
    y_true = df[target_columns].to_numpy(dtype=float)
    y_pred = df[PREDICTION_COLUMNS].to_numpy(dtype=float)
    horizontal_true = y_true[:, :2]
    horizontal_pred = y_pred[:, :2]

    return {
        "rows": int(len(df)),
        "rmse_m_per_timestep": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "horizontal_rmse_m_per_timestep": float(np.sqrt(mean_squared_error(horizontal_true, horizontal_pred))),
        "horizontal_r2": float(r2_score(horizontal_true, horizontal_pred)),
        "per_target_rmse": {
            TARGET_COLUMNS[idx]: float(np.sqrt(mean_squared_error(y_true[:, idx], y_pred[:, idx])))
            for idx in range(3)
        },
        "per_target_r2": {
            TARGET_COLUMNS[idx]: float(r2_score(y_true[:, idx], y_pred[:, idx]))
            for idx in range(3)
        },
    }


def grouped_metrics(df: pd.DataFrame, group_column: str) -> dict:
    return {
        group: calculate_metrics(group_df)
        for group, group_df in df.groupby(group_column)
    }


def main() -> None:
    attack_files = sorted(DOWNLOADS_DIR.glob("*B747-attack*.csv"))
    if not attack_files:
        raise FileNotFoundError(f"No attack CSVs found in {DOWNLOADS_DIR}")

    attack_df = pd.concat([load_attack_file(path) for path in attack_files], ignore_index=True)
    basic_valid_df = attack_df[attack_df["basic_valid"]].copy()
    cleaned_valid_df = attack_df[attack_df["cleaned_valid"]].copy()

    summary = {
        "note": (
            "Surrogate uses clean onboard sensors only. Main metrics compare prediction "
            "against true clean position recovered by subtracting spoof offsets from GPS columns."
        ),
        "interpretation": (
            "Metrics against spoofed GPS are intentionally labelled as the wrong surrogate metric. "
            "Low spoofed-GPS R2 means the spoofing attack diverges from the aircraft physics, which is "
            "what Dhairya's EKF detector should catch."
        ),
        "files_evaluated": [path.name for path in attack_files],
        "total_rows_before_last_row_drop": int(sum(len(pd.read_csv(path, usecols=["timestamp"])) for path in attack_files)),
        "total_eval_rows_after_last_row_drop": int(len(attack_df)),
        "basic_valid_filter": {
            "max_timestep_seconds": MAX_TIMESTEP_SECONDS,
            "max_horizontal_speed_ms": MAX_HORIZONTAL_SPEED_MS,
            "max_abs_altitude_delta_m": MAX_ABS_ALTITUDE_DELTA_M,
        },
        "cleaned_valid_filter": {
            "max_physics_label_horizontal_error_m": MAX_PHYSICS_LABEL_HORIZONTAL_ERROR_M,
        },
        "true_clean_position_basic_valid": calculate_metrics(basic_valid_df),
        "true_clean_position_cleaned_valid": calculate_metrics(cleaned_valid_df),
        "spoofed_gps_position_basic_valid_wrong_metric": calculate_metrics(
            basic_valid_df,
            SPOOFED_TARGET_COLUMNS,
        ),
        "by_attack_cleaned_valid": grouped_metrics(cleaned_valid_df, "attack_type"),
        "by_route_cleaned_valid": grouped_metrics(cleaned_valid_df, "route_id"),
        "by_file_cleaned_valid": grouped_metrics(cleaned_valid_df, "source_file"),
        "by_spoofing_active_cleaned_valid": {
            str(group): calculate_metrics(group_df)
            for group, group_df in cleaned_valid_df.groupby("spoofing_active")
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({
        "files": len(attack_files),
        "true_clean_position_basic_valid": summary["true_clean_position_basic_valid"],
        "true_clean_position_cleaned_valid": summary["true_clean_position_cleaned_valid"],
        "spoofed_gps_position_basic_valid_wrong_metric": summary["spoofed_gps_position_basic_valid_wrong_metric"],
        "saved": str(RESULTS_PATH),
    }, indent=2))


if __name__ == "__main__":
    main()
