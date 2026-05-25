"""
Hybrid gated EKF for GNSS spoofing detection and fallback navigation.

Core behaviour:
1. Clean onboard sensors go into the surrogate model.
2. The surrogate predicts the next aircraft movement.
3. The filter compares the GPS observation against that prediction.
4. If the GPS innovation is normal, GPS is trusted and used to correct drift.
5. If the GPS innovation is too large, GPS is rejected and the filter falls back
   to surrogate/dead-reckoning prediction instead of being dragged by spoofed GPS.

State vector:
    x = [lat_deg, lon_deg, alt_m, v_north_mps, v_east_mps, v_down_mps]

This intentionally gates the GPS before applying the measurement update.
That is the important change from the earlier "update first, detect after" flow.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np

try:
    from surrogate_model.predict import SurrogatePredictor
except Exception:  # pragma: no cover - gives a clear error at runtime if missing
    SurrogatePredictor = None  # type: ignore


METRES_PER_DEG_LAT = 111_320.0
MIN_COS_LAT = 1e-6


REQUIRED_SENSOR_COLUMNS = [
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
    "dt_seconds",
]


@dataclass
class GatedEKFConfig:
    """Tuning parameters for the hybrid gated EKF."""

    # GPS trust model. These are converted into degrees internally.
    gps_horizontal_std_m: float = 8.0
    gps_altitude_std_m: float = 15.0

    # Surrogate/dead-reckoning process uncertainty per step.
    # Larger values make the filter more willing to accept GPS corrections.
    process_horizontal_std_m: float = 4.0
    process_altitude_std_m: float = 3.0
    process_velocity_std_mps: float = 2.0

    # Main chi-style innovation gate. 3.0 is a practical starting threshold.
    detection_threshold: float = 3.0

    # Hard safety gate for obvious attacks. These reject immediately even if the
    # covariance is accidentally too large.
    hard_reject_horizontal_m: float = 120.0
    hard_reject_altitude_m: float = 80.0

    # Hysteresis: after fallback, require this many trusted readings before
    # declaring GPS recovered. The update is still allowed when trusted.
    recovery_steps_required: int = 3
    recovery_threshold: float = 2.0

    # Initial covariance.
    initial_horizontal_std_m: float = 20.0
    initial_altitude_std_m: float = 30.0
    initial_velocity_std_mps: float = 20.0


@dataclass
class StepDiagnostics:
    timestamp: Any
    gps_update_used: bool
    fallback_active: bool
    spoofing_flag: bool
    mahalanobis_distance: float
    detection_threshold: float
    innovation_lat_deg: float
    innovation_lon_deg: float
    innovation_alt_m: float
    innovation_horizontal_m: float
    surrogate_lat_deg: float
    surrogate_lon_deg: float
    surrogate_alt_m: float
    surrogate_delta_north_m: float
    surrogate_delta_east_m: float
    surrogate_delta_alt_m: float
    rejected_reason: str
    suspicious_streak: int
    trusted_recovery_streak: int


@dataclass
class EKFStepResult:
    state: np.ndarray
    covariance: np.ndarray
    diagnostics: StepDiagnostics

    @property
    def lat_deg(self) -> float:
        return float(self.state[0])

    @property
    def lon_deg(self) -> float:
        return float(self.state[1])

    @property
    def alt_m(self) -> float:
        return float(self.state[2])


class HybridGatedEKF:
    """
    Surrogate-predicted, GPS-gated navigation filter.

    Important: `step()` never blindly corrects with GPS. It first compares GPS
    with the surrogate-predicted state. Only trusted GPS observations are used
    in the Kalman measurement update.
    """

    def __init__(
        self,
        initial_lat_deg: float,
        initial_lon_deg: float,
        initial_alt_m: float,
        predictor: Optional[Any] = None,
        config: Optional[GatedEKFConfig] = None,
    ) -> None:
        self.config = config or GatedEKFConfig()
        if predictor is None:
            if SurrogatePredictor is None:
                raise ImportError(
                    "Could not import surrogate_model.predict.SurrogatePredictor. "
                    "Place this package in the repo root or pass predictor=... manually."
                )
            predictor = SurrogatePredictor()

        self.predictor = predictor
        self.x = np.array(
            [initial_lat_deg, initial_lon_deg, initial_alt_m, 0.0, 0.0, 0.0],
            dtype=float,
        )
        self.P = self._initial_covariance(initial_lat_deg)
        self._fallback_active = False
        self._suspicious_streak = 0
        self._trusted_recovery_streak = 0

    @staticmethod
    def metres_per_deg_lon(lat_deg: float) -> float:
        return METRES_PER_DEG_LAT * max(abs(np.cos(np.deg2rad(lat_deg))), MIN_COS_LAT)

    @staticmethod
    def lon_delta_to_m(delta_lon_deg: float, lat_deg: float) -> float:
        return delta_lon_deg * HybridGatedEKF.metres_per_deg_lon(lat_deg)

    @staticmethod
    def lat_delta_to_m(delta_lat_deg: float) -> float:
        return delta_lat_deg * METRES_PER_DEG_LAT

    def _initial_covariance(self, lat_deg: float) -> np.ndarray:
        c = self.config
        lat_std_deg = c.initial_horizontal_std_m / METRES_PER_DEG_LAT
        lon_std_deg = c.initial_horizontal_std_m / self.metres_per_deg_lon(lat_deg)
        return np.diag(
            [
                lat_std_deg**2,
                lon_std_deg**2,
                c.initial_altitude_std_m**2,
                c.initial_velocity_std_mps**2,
                c.initial_velocity_std_mps**2,
                c.initial_velocity_std_mps**2,
            ]
        )

    def _process_noise(self, lat_deg: float) -> np.ndarray:
        c = self.config
        lat_std_deg = c.process_horizontal_std_m / METRES_PER_DEG_LAT
        lon_std_deg = c.process_horizontal_std_m / self.metres_per_deg_lon(lat_deg)
        return np.diag(
            [
                lat_std_deg**2,
                lon_std_deg**2,
                c.process_altitude_std_m**2,
                c.process_velocity_std_mps**2,
                c.process_velocity_std_mps**2,
                c.process_velocity_std_mps**2,
            ]
        )

    def _measurement_noise(self, lat_deg: float) -> np.ndarray:
        c = self.config
        lat_std_deg = c.gps_horizontal_std_m / METRES_PER_DEG_LAT
        lon_std_deg = c.gps_horizontal_std_m / self.metres_per_deg_lon(lat_deg)
        return np.diag([lat_std_deg**2, lon_std_deg**2, c.gps_altitude_std_m**2])

    def _predict_state_with_surrogate(self, sensor_row: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
        delta = np.asarray(self.predictor.predict_delta(sensor_row), dtype=float).reshape(3)
        delta_north_m, delta_east_m, delta_alt_m = delta
        dt = float(sensor_row.get("dt_seconds", 0.0))

        next_x = self.x.copy()
        lat_deg = float(next_x[0])
        next_x[0] += delta_north_m / METRES_PER_DEG_LAT
        next_x[1] += delta_east_m / self.metres_per_deg_lon(lat_deg)
        next_x[2] += delta_alt_m

        if dt > 0.0:
            next_x[3] = delta_north_m / dt
            next_x[4] = delta_east_m / dt
            next_x[5] = -delta_alt_m / dt

        return next_x, delta

    def _innovation_metrics(
        self,
        predicted_x: np.ndarray,
        predicted_P: np.ndarray,
        gps_z: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        H = np.zeros((3, 6), dtype=float)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        H[2, 2] = 1.0

        R = self._measurement_noise(float(predicted_x[0]))
        y = gps_z - H @ predicted_x
        S = H @ predicted_P @ H.T + R

        try:
            mahalanobis = float(np.sqrt(y.T @ np.linalg.inv(S) @ y))
        except np.linalg.LinAlgError:
            mahalanobis = float("inf")

        horiz_m = float(
            np.hypot(
                self.lat_delta_to_m(y[0]),
                self.lon_delta_to_m(y[1], float(predicted_x[0])),
            )
        )
        alt_m = float(abs(y[2]))
        return y, S, mahalanobis, horiz_m, alt_m

    def _gps_is_trusted(self, mahalanobis: float, horiz_m: float, alt_m: float) -> Tuple[bool, str]:
        c = self.config
        if not np.isfinite(mahalanobis):
            return False, "non_finite_innovation"
        if horiz_m >= c.hard_reject_horizontal_m:
            return False, "hard_horizontal_reject"
        if alt_m >= c.hard_reject_altitude_m:
            return False, "hard_altitude_reject"
        if mahalanobis >= c.detection_threshold:
            return False, "mahalanobis_gate_reject"
        return True, "trusted"

    def _kalman_update(self, predicted_x: np.ndarray, predicted_P: np.ndarray, y: np.ndarray, S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        H = np.zeros((3, 6), dtype=float)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        H[2, 2] = 1.0

        K = predicted_P @ H.T @ np.linalg.inv(S)
        updated_x = predicted_x + K @ y

        # Joseph form improves numerical stability.
        I = np.eye(6)
        R = self._measurement_noise(float(predicted_x[0]))
        updated_P = (I - K @ H) @ predicted_P @ (I - K @ H).T + K @ R @ K.T
        return updated_x, updated_P

    def step(
        self,
        sensor_row: Dict[str, float],
        gps_observation: Iterable[float],
        timestamp: Any = None,
    ) -> EKFStepResult:
        """
        Run one hybrid EKF step.

        Args:
            sensor_row: Clean onboard sensor values only. Do not spoof these.
            gps_observation: [lat_deg, lon_deg, alt_m] at the predicted timestep.
                If sensor_row is row i, this should normally be GPS from row i+1.
                This may be clean GPS or spoofed GPS depending on the scenario.
            timestamp: Optional value forwarded to diagnostics.

        Returns:
            EKFStepResult with state, covariance, and detection diagnostics.
        """
        missing = [col for col in REQUIRED_SENSOR_COLUMNS if col not in sensor_row]
        if missing:
            raise KeyError(f"sensor_row is missing required column(s): {missing}")

        gps_z = np.asarray(list(gps_observation), dtype=float).reshape(3)

        predicted_x, delta = self._predict_state_with_surrogate(sensor_row)
        F = np.eye(6)
        predicted_P = F @ self.P @ F.T + self._process_noise(float(predicted_x[0]))

        y, S, mahalanobis, horiz_m, alt_m = self._innovation_metrics(predicted_x, predicted_P, gps_z)
        trusted, reason = self._gps_is_trusted(mahalanobis, horiz_m, alt_m)

        if trusted:
            # GPS is behaving like clean GPS, so use it to correct surrogate drift.
            updated_x, updated_P = self._kalman_update(predicted_x, predicted_P, y, S)
            self.x, self.P = updated_x, updated_P
            self._suspicious_streak = 0

            if self._fallback_active and mahalanobis <= self.config.recovery_threshold:
                self._trusted_recovery_streak += 1
                if self._trusted_recovery_streak >= self.config.recovery_steps_required:
                    self._fallback_active = False
            else:
                self._trusted_recovery_streak = 0
        else:
            # GPS looks spoofed or inconsistent, so do not update with it.
            # This is the fallback: keep the surrogate-predicted state.
            self.x, self.P = predicted_x, predicted_P
            self._fallback_active = True
            self._suspicious_streak += 1
            self._trusted_recovery_streak = 0

        diagnostics = StepDiagnostics(
            timestamp=timestamp,
            gps_update_used=trusted,
            fallback_active=self._fallback_active,
            spoofing_flag=not trusted,
            mahalanobis_distance=mahalanobis,
            detection_threshold=self.config.detection_threshold,
            innovation_lat_deg=float(y[0]),
            innovation_lon_deg=float(y[1]),
            innovation_alt_m=float(y[2]),
            innovation_horizontal_m=horiz_m,
            surrogate_lat_deg=float(predicted_x[0]),
            surrogate_lon_deg=float(predicted_x[1]),
            surrogate_alt_m=float(predicted_x[2]),
            surrogate_delta_north_m=float(delta[0]),
            surrogate_delta_east_m=float(delta[1]),
            surrogate_delta_alt_m=float(delta[2]),
            rejected_reason=reason,
            suspicious_streak=self._suspicious_streak,
            trusted_recovery_streak=self._trusted_recovery_streak,
        )
        return EKFStepResult(self.x.copy(), self.P.copy(), diagnostics)

    def state_dict(self) -> Dict[str, float]:
        return {
            "ekf_latitude": float(self.x[0]),
            "ekf_longitude": float(self.x[1]),
            "ekf_altitude_m": float(self.x[2]),
            "ekf_v_north_mps": float(self.x[3]),
            "ekf_v_east_mps": float(self.x[4]),
            "ekf_v_down_mps": float(self.x[5]),
        }


def diagnostics_to_dict(diagnostics: StepDiagnostics) -> Dict[str, Any]:
    return asdict(diagnostics)
