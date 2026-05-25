import os
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
RAW_DATA_DIR = os.path.join(REPO_ROOT, "Data", "raw")
PROCESSED_DATA_DIR = os.path.join(REPO_ROOT, "Data", "processed")
OUTPUT_FILE = os.path.join(PROCESSED_DATA_DIR, "surrogate_training_data.csv")

R_EARTH_M = 6371000.0
MAX_TIMESTEP_SECONDS = 2.0
MAX_HORIZONTAL_SPEED_MS = 350.0
MAX_ABS_ALTITUDE_DELTA_M = 25.0
MAX_PHYSICS_LABEL_HORIZONTAL_ERROR_M = 25.0

REQUIRED_COLUMNS = [
    "timestamp",
    "latitude",
    "longitude",
    "altitude_m",
    "baro_altitude_m",
    "ground_speed_ms",
    "true_airspeed_ms",
    "vertical_speed_ms",
    "heading_deg",
    "pitch_deg",
    "roll_deg",
    "yaw_rate_degs",
    "angle_of_attack_deg",
    "sideslip_deg",
    "throttle_pct",
    "elevator_deg",
    "aileron_deg",
    "rudder_deg",
    "air_density_kgm3",
    "mach",
    "n1_engine0_pct",
    "thrust_lbs_total",
    "load_factor_nz",
]


def latlon_to_local_meters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert latitude/longitude into local north/east metre coordinates.

    The first point in each file is used as the local origin so the model
    learns deltas in a stable, EKF-friendly Cartesian frame.
    """
    df = df.copy()

    lat0 = np.deg2rad(df["latitude"].iloc[0])
    lon0 = np.unwrap(np.deg2rad(df["longitude"].to_numpy()))[0]

    lat = np.deg2rad(df["latitude"].to_numpy())
    lon = np.unwrap(np.deg2rad(df["longitude"].to_numpy()))

    df["north_m"] = (lat - lat0) * R_EARTH_M
    df["east_m"] = (lon - lon0) * R_EARTH_M * np.cos(lat)

    return df


def normalize_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the time delta to the next row.

    This aligns dt_seconds with the next-step delta targets.
    """
    numeric_timestamp = pd.to_numeric(df["timestamp"], errors="coerce")
    if numeric_timestamp.notna().all():
        df["dt_seconds"] = numeric_timestamp.diff().shift(-1).fillna(0.0)
    else:
        parsed_timestamp = pd.to_datetime(df["timestamp"], errors="coerce")
        df["dt_seconds"] = parsed_timestamp.diff().dt.total_seconds().shift(-1).fillna(0.0)

    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived onboard sensor features for the surrogate model.
    """
    df = df.copy()
    df = normalize_timestamps(df)

    heading_rad = np.deg2rad(df["heading_deg"])
    pitch_rad = np.deg2rad(df["pitch_deg"])
    roll_rad = np.deg2rad(df["roll_deg"])

    df["heading_sin"] = np.sin(heading_rad)
    df["heading_cos"] = np.cos(heading_rad)
    df["pitch_sin"] = np.sin(pitch_rad)
    df["pitch_cos"] = np.cos(pitch_rad)
    df["roll_sin"] = np.sin(roll_rad)
    df["roll_cos"] = np.cos(roll_rad)

    df["physics_delta_north_m"] = (
        df["ground_speed_ms"] * df["heading_cos"] * df["dt_seconds"]
    )
    df["physics_delta_east_m"] = (
        df["ground_speed_ms"] * df["heading_sin"] * df["dt_seconds"]
    )
    df["physics_delta_alt_m"] = df["vertical_speed_ms"] * df["dt_seconds"]

    return df


def add_route_metadata(df: pd.DataFrame, filename: str) -> pd.DataFrame:
    """
    Add route/variant labels for route-level validation and metric reporting.
    """
    df = df.copy()

    if "-B747-" in filename:
        route_id, variant_part = filename.split("-B747-", maxsplit=1)
        variant_id = variant_part.split("-JSB.csv")[0]
    else:
        route_id = "original_single_route"
        variant_id = filename.replace(".csv", "")

    df["route_id"] = route_id
    df["variant_id"] = variant_id

    return df


def add_delta_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add next-step position deltas that the model learns to predict.

    For EKF integration we want movement in local metres between the current
    state and the next state. The model is trained on these one-step deltas,
    which the EKF can then use as predicted state increments.
    """
    df = df.copy()

    lat = np.deg2rad(df["latitude"].to_numpy())
    lon = np.unwrap(np.deg2rad(df["longitude"].to_numpy()))
    next_lat = np.roll(lat, -1)
    next_lon = np.roll(lon, -1)
    midpoint_lat = (lat + next_lat) / 2.0

    # Compute targets from GPS-based position and altitude.
    # These deltas are derived from GPS-based position, but are only used
    # as training targets, not as model inputs.
    df["delta_north_m"] = (next_lat - lat) * R_EARTH_M
    df["delta_east_m"] = (next_lon - lon) * R_EARTH_M * np.cos(midpoint_lat)
    df["delta_alt_m"] = df["altitude_m"].shift(-1) - df["altitude_m"]
    df["residual_delta_north_m"] = df["delta_north_m"] - df["physics_delta_north_m"]
    df["residual_delta_east_m"] = df["delta_east_m"] - df["physics_delta_east_m"]
    df["residual_delta_alt_m"] = df["delta_alt_m"] - df["physics_delta_alt_m"]

    return df.dropna().reset_index(drop=True)


def filter_physical_steps(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows whose next-step target is physically implausible.

    This catches timestamp issues, longitude discontinuities, and simulator
    export jumps before they can dominate the training loss.
    """
    df = df.copy()
    horizontal_step_m = np.sqrt(df["delta_north_m"] ** 2 + df["delta_east_m"] ** 2)
    safe_dt = df["dt_seconds"].replace(0.0, np.nan)
    horizontal_speed_ms = horizontal_step_m / safe_dt
    physics_label_horizontal_error_m = np.sqrt(
        (df["delta_north_m"] - df["physics_delta_north_m"]) ** 2
        + (df["delta_east_m"] - df["physics_delta_east_m"]) ** 2
    )

    keep_mask = (
        df["dt_seconds"].gt(0.0)
        & df["dt_seconds"].le(MAX_TIMESTEP_SECONDS)
        & horizontal_speed_ms.le(MAX_HORIZONTAL_SPEED_MS)
        & df["delta_alt_m"].abs().le(MAX_ABS_ALTITUDE_DELTA_M)
        & physics_label_horizontal_error_m.le(MAX_PHYSICS_LABEL_HORIZONTAL_ERROR_M)
    )

    removed = int((~keep_mask).sum())
    if removed:
        filename = df["source_file"].iloc[0]
        print(f"Filtered {removed} physically invalid row(s) from {filename}.")

    df["horizontal_speed_label_ms"] = horizontal_speed_ms
    df["physics_label_horizontal_error_m"] = physics_label_horizontal_error_m
    return df.loc[keep_mask].reset_index(drop=True)


def select_training_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only columns needed for model training, validation, and auditability.
    """
    training_columns = [
        "timestamp",
        "source_file",
        "route_id",
        "variant_id",
        "baro_altitude_m",
        "ground_speed_ms",
        "true_airspeed_ms",
        "vertical_speed_ms",
        "yaw_rate_degs",
        "angle_of_attack_deg",
        "sideslip_deg",
        "throttle_pct",
        "elevator_deg",
        "aileron_deg",
        "rudder_deg",
        "air_density_kgm3",
        "mach",
        "n1_engine0_pct",
        "thrust_lbs_total",
        "load_factor_nz",
        "dt_seconds",
        "heading_sin",
        "heading_cos",
        "pitch_sin",
        "pitch_cos",
        "roll_sin",
        "roll_cos",
        "physics_delta_north_m",
        "physics_delta_east_m",
        "physics_delta_alt_m",
        "delta_north_m",
        "delta_east_m",
        "delta_alt_m",
        "residual_delta_north_m",
        "residual_delta_east_m",
        "residual_delta_alt_m",
        "horizontal_speed_label_ms",
        "physics_label_horizontal_error_m",
    ]

    return df[training_columns].copy()


def validate_required_columns(df: pd.DataFrame, filename: str) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{filename} is missing columns: {missing}")


def load_variant_csv(path: str, filename: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["source_file"] = filename

    validate_required_columns(df, filename)
    df = df.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)
    df = add_route_metadata(df, filename)
    df = latlon_to_local_meters(df)
    df = add_engineered_features(df)
    df = add_delta_targets(df)
    df = filter_physical_steps(df)
    df = select_training_columns(df)

    return df


def load_all_csvs() -> pd.DataFrame:
    variants = []

    for filename in sorted(os.listdir(RAW_DATA_DIR)):
        if not filename.endswith(".csv"):
            continue

        path = os.path.join(RAW_DATA_DIR, filename)
        variants.append(load_variant_csv(path, filename))

    if not variants:
        raise FileNotFoundError("No CSV files found in Data/raw")

    return pd.concat(variants, ignore_index=True)


def main():
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    df = load_all_csvs()

    print("Prepared dataset shape:", df.shape)
    print("Sources:")
    print(df["source_file"].value_counts())

    print("\nTarget statistics:")
    print(df[["delta_north_m", "delta_east_m", "delta_alt_m"]].describe())

    print("\nRoutes:")
    print(df["route_id"].value_counts())

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved prepared dataset to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
