import os
import sys

import joblib
import pandas as pd

sys.path.append(os.path.dirname(__file__))
from train_surrogate import FEATURE_COLUMNS

FORBIDDEN_INFERENCE_COLUMNS = {
    "latitude",
    "longitude",
    "altitude_m",
    "north_m",
    "east_m",
    "delta_north_m",
    "delta_east_m",
    "delta_alt_m",
    "residual_delta_north_m",
    "residual_delta_east_m",
    "residual_delta_alt_m",
}

REQUIRED_DERIVED_COLUMNS = {
    "heading_sin",
    "heading_cos",
    "pitch_sin",
    "pitch_cos",
    "roll_sin",
    "roll_cos",
}

# Load the processed training data
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
data_path = os.path.join(REPO_ROOT, "Data", "processed", "surrogate_training_data.csv")
scaler_x_path = os.path.join(REPO_ROOT, "surrogate_model", "artifacts", "scaler_x.joblib")
df = pd.read_csv(data_path)

print("Feature Leakage Check:")
print("======================")

forbidden_used = sorted(FORBIDDEN_INFERENCE_COLUMNS.intersection(FEATURE_COLUMNS))
if forbidden_used:
    raise ValueError(f"Forbidden inference feature(s) found: {forbidden_used}")

missing_derived = sorted(REQUIRED_DERIVED_COLUMNS.difference(FEATURE_COLUMNS))
if missing_derived:
    raise ValueError(f"Expected derived angle feature(s) missing: {missing_derived}")

scaler_x = joblib.load(scaler_x_path)
if getattr(scaler_x, "n_features_in_", len(FEATURE_COLUMNS)) != len(FEATURE_COLUMNS):
    raise ValueError(
        "scaler_x feature count does not match train_surrogate.FEATURE_COLUMNS"
    )

print("PASS: No GPS or target columns are used as inference features.")
print("PASS: Physics delta features are allowed because they are computed from onboard sensors.")
print(f"PASS: scaler_x expects {len(FEATURE_COLUMNS)} inference features.")
print()

correlations = [
    ("physics_delta_north_m", "delta_north_m"),
    ("physics_delta_east_m", "delta_east_m"),
    ("physics_delta_alt_m", "delta_alt_m"),
    ("ground_speed_ms", "delta_north_m"),
    ("ground_speed_ms", "delta_east_m"),
    ("true_airspeed_ms", "delta_north_m"),
    ("true_airspeed_ms", "delta_east_m"),
]

for feature, target in correlations:
    if feature in df.columns and target in df.columns:
        corr = df[feature].corr(df[target])
        print(f"{feature} vs {target}: {corr:.4f}")
    else:
        print(f"Missing column: {feature} or {target}")
