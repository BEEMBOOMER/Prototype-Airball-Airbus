import os
import json
import joblib
import numpy as np
import torch

FEATURE_COLUMNS = [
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
]

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH_DEFAULT = os.path.join(BASE_DIR, "artifacts", "surrogate_model_scripted.pt")
SCALER_X_PATH_DEFAULT = os.path.join(BASE_DIR, "artifacts", "scaler_x.joblib")
SCALER_Y_PATH_DEFAULT = os.path.join(BASE_DIR, "artifacts", "scaler_y.joblib")
INFERENCE_CONFIG_PATH_DEFAULT = os.path.join(BASE_DIR, "artifacts", "inference_config.json")


def _check_required_columns(sensor_row: dict):
    missing = [col for col in FEATURE_COLUMNS if col not in sensor_row]
    if missing:
        raise KeyError(f"Missing required feature(s): {missing}")


def _add_derived_features(sensor_row: dict) -> dict:
    heading_rad = np.deg2rad(sensor_row["heading_deg"])
    pitch_rad = np.deg2rad(sensor_row["pitch_deg"])
    roll_rad = np.deg2rad(sensor_row["roll_deg"])

    sensor_row["heading_sin"] = np.sin(heading_rad)
    sensor_row["heading_cos"] = np.cos(heading_rad)
    sensor_row["pitch_sin"] = np.sin(pitch_rad)
    sensor_row["pitch_cos"] = np.cos(pitch_rad)
    sensor_row["roll_sin"] = np.sin(roll_rad)
    sensor_row["roll_cos"] = np.cos(roll_rad)
    sensor_row["physics_delta_north_m"] = (
        sensor_row["ground_speed_ms"] * sensor_row["heading_cos"] * sensor_row["dt_seconds"]
    )
    sensor_row["physics_delta_east_m"] = (
        sensor_row["ground_speed_ms"] * sensor_row["heading_sin"] * sensor_row["dt_seconds"]
    )
    sensor_row["physics_delta_alt_m"] = sensor_row["vertical_speed_ms"] * sensor_row["dt_seconds"]

    return sensor_row


def _build_feature_vector(sensor_row: dict) -> np.ndarray:
    return np.array([sensor_row[col] for col in FEATURE_COLUMNS], dtype=np.float32).reshape(1, -1)


class SurrogatePredictor:
    """
    EKF-friendly wrapper for next-step movement predictions.

    The predictor expects an onboard sensor row and returns
    [delta_north_m, delta_east_m, delta_alt_m].
    """

    def __init__(
        self,
        model_path=MODEL_PATH_DEFAULT,
        scaler_x_path=SCALER_X_PATH_DEFAULT,
        scaler_y_path=SCALER_Y_PATH_DEFAULT,
        inference_config_path=INFERENCE_CONFIG_PATH_DEFAULT,
    ):
        self.model = torch.jit.load(model_path, map_location="cpu")
        self.model.eval()

        self.scaler_x = joblib.load(scaler_x_path)
        self.scaler_y = joblib.load(scaler_y_path)
        self.use_residual_model = True
        if os.path.exists(inference_config_path):
            with open(inference_config_path, "r") as f:
                config = json.load(f)
            self.use_residual_model = bool(config.get("use_residual_model", True))

    def predict_delta(self, sensor_row: dict) -> np.ndarray:
        sensor_row = sensor_row.copy()
        if "dt_seconds" not in sensor_row:
            raise KeyError(
                "dt_seconds is required for SurrogatePredictor to align with model training."
            )

        sensor_row = _add_derived_features(sensor_row)
        _check_required_columns(sensor_row)

        x = _build_feature_vector(sensor_row)
        x_scaled = self.scaler_x.transform(x)

        with torch.no_grad():
            y_scaled = self.model(torch.tensor(x_scaled, dtype=torch.float32)).numpy()

        residual = self.scaler_y.inverse_transform(y_scaled)[0]
        physics = np.array(
            [
                sensor_row["physics_delta_north_m"],
                sensor_row["physics_delta_east_m"],
                sensor_row["physics_delta_alt_m"],
            ],
            dtype=np.float32,
        )
        if not self.use_residual_model:
            return physics

        return residual + physics


if __name__ == "__main__":
    predictor = SurrogatePredictor()

    example_sensor_row = {
        "baro_altitude_m": 3000.0,
        "ground_speed_ms": 144.0,
        "true_airspeed_ms": 144.0,
        "vertical_speed_ms": 4.5,
        "heading_deg": 306.5,
        "pitch_deg": 7.2,
        "roll_deg": 0.05,
        "yaw_rate_degs": 0.0,
        "angle_of_attack_deg": 7.2,
        "sideslip_deg": 0.0,
        "throttle_pct": 90.0,
        "elevator_deg": -8.7,
        "aileron_deg": 0.0,
        "rudder_deg": 0.0,
        "air_density_kgm3": 0.909,
        "mach": 0.438,
        "n1_engine0_pct": 68.8,
        "thrust_lbs_total": 51000.0,
        "load_factor_nz": 0.99,
        "dt_seconds": 1.0,
    }

    delta = predictor.predict_delta(example_sensor_row)

    print("Predicted movement:")
    print(f"delta_north_m: {delta[0]:.3f}")
    print(f"delta_east_m: {delta[1]:.3f}")
    print(f"delta_alt_m: {delta[2]:.3f}")
