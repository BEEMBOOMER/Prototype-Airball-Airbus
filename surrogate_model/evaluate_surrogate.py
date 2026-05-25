import os
import json
import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DATA_FILE = os.path.join(REPO_ROOT, "Data", "processed", "surrogate_training_data.csv")
MODEL_PATH = os.path.join(REPO_ROOT, "surrogate_model", "artifacts", "surrogate_model_scripted.pt")
SCALER_X_PATH = os.path.join(REPO_ROOT, "surrogate_model", "artifacts", "scaler_x.joblib")
SCALER_Y_PATH = os.path.join(REPO_ROOT, "surrogate_model", "artifacts", "scaler_y.joblib")
INFERENCE_CONFIG_PATH = os.path.join(REPO_ROOT, "surrogate_model", "artifacts", "inference_config.json")
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "surrogate_model")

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

TARGET_COLUMNS = [
    "delta_north_m",
    "delta_east_m",
    "delta_alt_m",
]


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
    return val_df


def load_artifacts():
    scaler_x = joblib.load(SCALER_X_PATH)
    scaler_y = joblib.load(SCALER_Y_PATH)
    model = torch.jit.load(MODEL_PATH, map_location="cpu")
    model.eval()
    return scaler_x, scaler_y, model


def predict_values(model: torch.nn.Module, scaler_x, scaler_y, X: np.ndarray) -> np.ndarray:
    X_scaled = scaler_x.transform(X)
    with torch.no_grad():
        y_pred_scaled = model(torch.tensor(X_scaled, dtype=torch.float32)).numpy()
    return scaler_y.inverse_transform(y_pred_scaled)


def plot_target_predictions(y_true: np.ndarray, y_pred: np.ndarray, target: str) -> None:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    plt.figure(figsize=(10, 5))
    plt.plot(y_true[:1000], label="Actual")
    plt.plot(y_pred[:1000], label="Predicted")
    plt.title(f"{target} prediction | RMSE={rmse:.3f} m | R2={r2:.3f}")
    plt.xlabel("Timestep")
    plt.ylabel("Movement per timestep (m)")
    plt.legend()
    plt.tight_layout()

    output_path = os.path.join(RESULTS_DIR, f"{target}_prediction.png")
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved {output_path}")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    val_df = load_validation_data()
    X = val_df[FEATURE_COLUMNS].values.astype(np.float32)
    y_true = val_df[TARGET_COLUMNS].values.astype(np.float32)
    physics = val_df[
        ["physics_delta_north_m", "physics_delta_east_m", "physics_delta_alt_m"]
    ].values.astype(np.float32)

    scaler_x, scaler_y, model = load_artifacts()
    residual_pred = predict_values(model, scaler_x, scaler_y, X)
    use_residual_model = True
    if os.path.exists(INFERENCE_CONFIG_PATH):
        with open(INFERENCE_CONFIG_PATH, "r") as f:
            use_residual_model = bool(json.load(f).get("use_residual_model", True))
    y_pred = residual_pred + physics if use_residual_model else physics

    for idx, target in enumerate(TARGET_COLUMNS):
        plot_target_predictions(y_true[:, idx], y_pred[:, idx], target)


if __name__ == "__main__":
    main()
