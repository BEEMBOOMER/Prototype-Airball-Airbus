"""EKF scaffold and smoke test.

Purpose:
    Confirm the Extended Kalman Filter structure runs cleanly before real
    simulator data or the surrogate model is connected.

State vector:
    x = [lat_deg, lon_deg, alt_m, v_north_mps, v_east_mps, v_down_mps]

Observation vector:
    z = [gps_lat_deg, gps_lon_deg, gps_alt_m]

Success condition:
    This file runs 100 fake timesteps without errors and prints the final state.

Run:
    python ekf/ekf_scaffold.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from filterpy.kalman import ExtendedKalmanFilter

from detector.mahalanobis import mahalanobis_distance, is_spoofing


METRES_PER_DEG_LAT = 111_320.0


@dataclass(frozen=True)
class EKFConfig:
    """Basic configuration for the EKF smoke test."""

    dt: float = 0.1  # 10 Hz stream
    initial_lat: float = -27.3842  # rough Brisbane Airport latitude
    initial_lon: float = 153.1175  # rough Brisbane Airport longitude
    initial_alt_m: float = 1_000.0
    initial_v_north_mps: float = 120.0
    initial_v_east_mps: float = 80.0
    initial_v_down_mps: float = 0.0
    gps_noise_latlon_deg: float = 2e-5
    gps_noise_alt_m: float = 2.0
    spoofing_threshold: float = 3.0


def metres_per_deg_lon(lat_deg: float) -> float:
    """Approximate metres per degree longitude at a given latitude."""
    return METRES_PER_DEG_LAT * max(np.cos(np.deg2rad(lat_deg)), 1e-6)


def transition_jacobian(x: np.ndarray, dt: float) -> np.ndarray:
    """Return a simple constant-velocity transition Jacobian F.

    This is a placeholder transition model that can later be replaced or
    augmented with the surrogate aerodynamic model.
    """
    lat = float(x[0])
    f_matrix = np.eye(6)
    f_matrix[0, 3] = dt / METRES_PER_DEG_LAT
    f_matrix[1, 4] = dt / metres_per_deg_lon(lat)
    f_matrix[2, 5] = -dt  # v_down positive means altitude decreases
    return f_matrix


def observation_function(x: np.ndarray) -> np.ndarray:
    """Map state x to GPS-like observation z = [lat, lon, alt]."""
    return np.array([x[0], x[1], x[2]], dtype=float)


def observation_jacobian(_: np.ndarray) -> np.ndarray:
    """Return H, the Jacobian of h(x)."""
    h_matrix = np.zeros((3, 6))
    h_matrix[0, 0] = 1.0
    h_matrix[1, 1] = 1.0
    h_matrix[2, 2] = 1.0
    return h_matrix


def create_filter(config: EKFConfig) -> ExtendedKalmanFilter:
    """Create and initialise the EKF object."""
    ekf = ExtendedKalmanFilter(dim_x=6, dim_z=3)

    ekf.x = np.array(
        [
            config.initial_lat,
            config.initial_lon,
            config.initial_alt_m,
            config.initial_v_north_mps,
            config.initial_v_east_mps,
            config.initial_v_down_mps,
        ],
        dtype=float,
    )

    # Initial covariance: identity is positive definite and safe for scaffolding.
    ekf.P = np.eye(6)

    # Process noise placeholder values for the smoke test.
    ekf.Q = np.diag([1e-10, 1e-10, 0.05, 0.5, 0.5, 0.2])

    # Measurement noise for GPS lat/lon degrees and altitude metres.
    ekf.R = np.diag(
        [
            config.gps_noise_latlon_deg**2,
            config.gps_noise_latlon_deg**2,
            config.gps_noise_alt_m**2,
        ]
    )

    return ekf


def simulate_truth_step(x_truth: np.ndarray, dt: float) -> np.ndarray:
    """Move a fake aircraft using a simple constant-velocity model."""
    next_truth = x_truth.copy()
    next_truth[0] += x_truth[3] * dt / METRES_PER_DEG_LAT
    next_truth[1] += x_truth[4] * dt / metres_per_deg_lon(float(x_truth[0]))
    next_truth[2] -= x_truth[5] * dt
    return next_truth


def make_fake_gps_measurement(
    truth: np.ndarray,
    rng: np.random.Generator,
    config: EKFConfig,
    step: int,
) -> np.ndarray:
    """Create a fake GPS measurement.

    A small spoofing jump is injected after step 70 so the detector interface can
    be seen during the smoke test. The smoke test should continue running either
    way; it is not yet a final detection validation.
    """
    noise = np.array(
        [
            rng.normal(0.0, config.gps_noise_latlon_deg),
            rng.normal(0.0, config.gps_noise_latlon_deg),
            rng.normal(0.0, config.gps_noise_alt_m),
        ]
    )
    z = observation_function(truth) + noise

    if step >= 70:
        # Artificial GPS step-jump: about 500 m north/east equivalent.
        z[0] += 500.0 / METRES_PER_DEG_LAT
        z[1] += 500.0 / metres_per_deg_lon(float(truth[0]))

    return z


def run_smoke_test(num_steps: int = 100, seed: int = 42) -> dict[str, float]:
    """Run the EKF through fake data and return summary metrics."""
    config = EKFConfig()
    rng = np.random.default_rng(seed)

    ekf = create_filter(config)
    truth = ekf.x.copy()

    spoofing_flags = 0
    max_distance = 0.0

    for step in range(num_steps):
        truth = simulate_truth_step(truth, config.dt)
        z = make_fake_gps_measurement(truth, rng, config, step)

        # Predict using a simple constant-velocity transition matrix.
        ekf.F = transition_jacobian(ekf.x, config.dt)
        ekf.predict()

        # Update using GPS-like observation.
        ekf.update(z, HJacobian=observation_jacobian, Hx=observation_function)

        # Detector preview: innovation residual y and covariance S are produced
        # by FilterPy during update(). In clean flight this should be modest;
        # after the artificial jump it should increase.
        distance = mahalanobis_distance(ekf.y, ekf.S)
        max_distance = max(max_distance, distance)
        if is_spoofing(distance, config.spoofing_threshold):
            spoofing_flags += 1

    print("EKF smoke test completed.")
    print(f"Timesteps: {num_steps}")
    print(f"Final estimated state: {np.round(ekf.x, 6)}")
    print(f"Max Mahalanobis distance: {max_distance:.3f}")
    print(f"Spoofing flags above threshold: {spoofing_flags}")

    return {
        "timesteps": float(num_steps),
        "max_mahalanobis_distance": float(max_distance),
        "spoofing_flags": float(spoofing_flags),
        "final_lat": float(ekf.x[0]),
        "final_lon": float(ekf.x[1]),
        "final_alt_m": float(ekf.x[2]),
    }


if __name__ == "__main__":
    run_smoke_test()
