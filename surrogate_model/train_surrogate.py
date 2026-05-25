import os
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from model import SurrogateMLP

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DATA_FILE = os.path.join(REPO_ROOT, "Data", "processed", "surrogate_training_data.csv")
ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "surrogate_model")

MODEL_PATH = os.path.join(ARTIFACT_DIR, "surrogate_model.pt")
SCRIPTED_MODEL_PATH = os.path.join(ARTIFACT_DIR, "surrogate_model_scripted.pt")
SCALER_X_PATH = os.path.join(ARTIFACT_DIR, "scaler_x.joblib")
SCALER_Y_PATH = os.path.join(ARTIFACT_DIR, "scaler_y.joblib")
INFERENCE_CONFIG_PATH = os.path.join(ARTIFACT_DIR, "inference_config.json")
METRICS_PATH = os.path.join(RESULTS_DIR, "surrogate_metrics.json")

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

RESIDUAL_TARGET_COLUMNS = [
    "residual_delta_north_m",
    "residual_delta_east_m",
    "residual_delta_alt_m",
]

PHYSICS_COLUMNS = [
    "physics_delta_north_m",
    "physics_delta_east_m",
    "physics_delta_alt_m",
]

DEFAULT_VALIDATION_ROUTE = "JL771-SYD-NRT"


def create_train_val_split(df: pd.DataFrame):
    """
    Hold out a whole route when route metadata exists.

    This is stricter than random row splitting because the model must generalise
    to a flight path it did not see during training.
    """
    if "route_id" in df.columns:
        validation_route = os.environ.get("SURROGATE_VALIDATION_ROUTE", DEFAULT_VALIDATION_ROUTE)
        available_routes = sorted(df["route_id"].dropna().unique().tolist())
        if validation_route not in available_routes:
            validation_route = available_routes[0]
            print(f"Requested validation route not found. Using {validation_route}.")

        validation_mask = df["route_id"] == validation_route
    else:
        validation_mask = df["source_file"].str.contains("heading", case=False, na=False)

    train_df = df[~validation_mask].copy()
    val_df = df[validation_mask].copy()

    if len(val_df) == 0:
        print("No heading file found for validation. Falling back to 80/20 chronological split.")
        split_idx = int(len(df) * 0.8)
        train_df = df.iloc[:split_idx].copy()
        val_df = df.iloc[split_idx:].copy()

    return train_df, val_df


def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def prepare_arrays(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS].values.astype(np.float32)
    y = df[RESIDUAL_TARGET_COLUMNS].values.astype(np.float32)
    return X, y


def scale_dataset(X_train, y_train, X_val, y_val):
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_x.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train)
    X_val_scaled = scaler_x.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val)

    return scaler_x, scaler_y, X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled


def build_dataloader(X, y, batch_size=2048):
    dataset = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def evaluate_scaled(model: torch.nn.Module, X_scaled, y_scaled, loss_fn):
    model.eval()
    with torch.no_grad():
        predictions = model(torch.tensor(X_scaled, dtype=torch.float32))
        return loss_fn(predictions, torch.tensor(y_scaled, dtype=torch.float32)).item()


def add_physics_baseline(residual_predictions: np.ndarray, physics_values: np.ndarray) -> np.ndarray:
    return residual_predictions + physics_values


def compute_prediction_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    per_target_rmse = {}
    per_target_r2 = {}

    for idx, target in enumerate(TARGET_COLUMNS):
        per_target_rmse[target] = float(np.sqrt(mean_squared_error(y_true[:, idx], y_pred[:, idx])))
        per_target_r2[target] = float(r2_score(y_true[:, idx], y_pred[:, idx]))

    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "per_target_rmse": per_target_rmse,
        "per_target_r2": per_target_r2,
    }


def compute_group_metrics(df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, group_column: str) -> dict:
    if group_column not in df.columns:
        return {}

    metrics = {}
    for group in sorted(df[group_column].dropna().unique()):
        group_mask = (df[group_column] == group).to_numpy()
        metrics[group] = compute_prediction_metrics(y_true[group_mask], y_pred[group_mask])

    return metrics


def train():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    np.random.seed(42)
    torch.manual_seed(42)

    df = load_dataset(DATA_FILE)
    train_df, val_df = create_train_val_split(df)

    X_train, y_train_residual = prepare_arrays(train_df)
    X_val, y_val_residual = prepare_arrays(val_df)
    y_val = val_df[TARGET_COLUMNS].values.astype(np.float32)
    val_physics = val_df[PHYSICS_COLUMNS].values.astype(np.float32)

    scaler_x, scaler_y, X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled = (
        scale_dataset(X_train, y_train_residual, X_val, y_val_residual)
    )

    train_loader = build_dataloader(X_train_scaled, y_train_scaled)
    model = SurrogateMLP(input_dim=len(FEATURE_COLUMNS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    patience = 20
    patience_counter = 0
    epochs = 120

    for epoch in range(epochs):
        model.train()
        train_losses = []

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = loss_fn(predictions, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        val_loss = evaluate_scaled(model, X_val_scaled, y_val_scaled, loss_fn)
        mean_train_loss = float(np.mean(train_losses))
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch + 1:03d} | Train loss: {mean_train_loss:.6f} | Val loss: {val_loss:.6f} | LR: {current_lr:.2e}")

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    with torch.no_grad():
        val_predictions_scaled = model(torch.tensor(X_val_scaled, dtype=torch.float32)).numpy()

    val_residual_predictions_m = scaler_y.inverse_transform(val_predictions_scaled)
    val_predictions_m = add_physics_baseline(val_residual_predictions_m, val_physics)

    residual_model_metrics = compute_prediction_metrics(y_val, val_predictions_m)
    physics_baseline_metrics = compute_prediction_metrics(y_val, val_physics)

    use_residual_model = residual_model_metrics["rmse"] <= physics_baseline_metrics["rmse"]
    deployed_predictions_m = val_predictions_m if use_residual_model else val_physics
    final_metrics = compute_prediction_metrics(y_val, deployed_predictions_m)

    per_source_metrics = compute_group_metrics(val_df, y_val, val_predictions_m, "source_file")
    deployed_per_source_metrics = compute_group_metrics(val_df, y_val, deployed_predictions_m, "source_file")
    per_route_metrics = compute_group_metrics(val_df, y_val, deployed_predictions_m, "route_id")

    metrics = {
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "week2_targets": {
            "overall_r2": 0.92,
            "overall_rmse_m_per_timestep": 5.0,
        },
        "feature_columns": FEATURE_COLUMNS,
        "target_columns": TARGET_COLUMNS,
        "trained_target_columns": RESIDUAL_TARGET_COLUMNS,
        "prediction_method": (
            "physics baseline plus learned residual correction"
            if use_residual_model
            else "physics baseline only; residual correction disabled because it worsened validation RMSE"
        ),
        "use_residual_model": use_residual_model,
        "validation_strategy": "held-out route after filtering physically inconsistent labels",
        "overall_rmse_m_per_timestep": final_metrics["rmse"],
        "overall_r2": final_metrics["r2"],
        "per_target_rmse": final_metrics["per_target_rmse"],
        "per_target_r2": final_metrics["per_target_r2"],
        "physics_baseline_metrics": physics_baseline_metrics,
        "residual_model_metrics": residual_model_metrics,
        "residual_model_per_source_metrics": per_source_metrics,
        "per_source_metrics": deployed_per_source_metrics,
        "per_route_metrics": per_route_metrics,
        "validation_source_files": sorted(val_df["source_file"].unique().tolist()),
        "validation_routes": sorted(val_df["route_id"].unique().tolist()) if "route_id" in val_df.columns else [],
        "training_routes": sorted(train_df["route_id"].unique().tolist()) if "route_id" in train_df.columns else [],
        "target_status": (
            "Meets Week 2 target on cleaned held-out route."
            if final_metrics["r2"] >= 0.92 and final_metrics["rmse"] <= 5.0
            else "Below Week 2 target; report honestly without GPS/target leakage."
        ),
        "recommended_next_steps": [
            "Validate the sensor-label consistency filter with mentors.",
            "Collect replacement simulator exports for heavily filtered route/variant files.",
            "Run leave-one-route-out validation across every route before claiming robust production-level accuracy.",
            "Keep GPS-derived latitude/longitude out of inference features; use them only as labels.",
        ],
        "note": "Model predicts next-step movement in metres: delta_north_m, delta_east_m, delta_alt_m.",
    }

    print("\nFinal validation metrics:")
    print(json.dumps(metrics, indent=2))

    joblib.dump(scaler_x, SCALER_X_PATH)
    joblib.dump(scaler_y, SCALER_Y_PATH)
    with open(INFERENCE_CONFIG_PATH, "w") as f:
        json.dump(
            {
                "use_residual_model": use_residual_model,
                "prediction_method": metrics["prediction_method"],
                "validation_route": metrics["validation_routes"],
            },
            f,
            indent=2,
        )

    example_input = torch.tensor(X_val_scaled[:1], dtype=torch.float32)
    scripted_model = torch.jit.trace(model, example_input)
    scripted_model.save(SCRIPTED_MODEL_PATH)

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved scripted model to: {SCRIPTED_MODEL_PATH}")
    print(f"Saved X scaler to: {SCALER_X_PATH}")
    print(f"Saved y scaler to: {SCALER_Y_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    train()
