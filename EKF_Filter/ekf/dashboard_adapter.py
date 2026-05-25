"""
Dashboard adapter for the hybrid gated EKF.

This file keeps the updated repo structure unchanged:
    AirBall-main-updated/
    ├─ Dashboard/
    ├─ EKF_Filter/ekf/dashboard_adapter.py
    └─ surrogate_model/

It is called by Dashboard/integration.py once per playback tick.

Core behaviour:
- The surrogate receives clean onboard sensor values from the raw CSV row.
- The EKF predicts the next position using the surrogate.
- The current observed GPS is checked against that prediction before correction.
- Clean GPS corrects drift.
- Spoofed/inconsistent GPS is rejected and the filter falls back to prediction.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

# This adapter is loaded by Dashboard/integration.py as a file path, so Python
# does not automatically know the repo root. Add the existing repo folders to
# sys.path without moving or duplicating any files.
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
_DASHBOARD_DIR = _REPO_ROOT / "Dashboard"
for _path in (str(_REPO_ROOT), str(_DASHBOARD_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from config import MAHAL_THRESHOLD, PLAYBACK_HZ  # type: ignore  # Dashboard/config.py
from EKF_Filter.ekf.hybrid_gated_ekf import GatedEKFConfig, HybridGatedEKF
from surrogate_model.predict import SurrogatePredictor
from utils import haversine_m  # type: ignore  # Dashboard/utils.py

_EKF: Optional[HybridGatedEKF] = None
_SURROGATE_PREDICTOR: Optional[SurrogatePredictor] = None
_SURROGATE_STATE: Optional[np.ndarray] = None
_PREVIOUS_RAW: Optional[Dict[str, Any]] = None
_PREVIOUS_GPS: Optional[Dict[str, Any]] = None
_LAST_SCENARIO: str = "clean"

# Neutral fallbacks for CSVs that do not include the full surrogate feature set.
# These keep the dashboard running, but real simulator CSV values are used when present.
_DEFAULTS = {
    "angle_of_attack_deg": 0.0,
    "sideslip_deg": 0.0,
    "air_density_kgm3": 1.225,
    "n1_engine0_pct": 0.0,
    "thrust_lbs_total": 0.0,
}


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, "", "N/A"):
            return float(default)
        if isinstance(value, str) and value.strip().upper() == "N/A":
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _scenario_key(gps_row: Dict[str, Any]) -> str:
    if not bool(gps_row.get("spoofing_active", False)):
        return "clean"
    label = str(gps_row.get("spoofing_type", "spoofed")).strip().lower()
    if "drift" in label:
        return "drift"
    if "jump" in label or "step" in label:
        return "jump"
    if "multi" in label:
        return "multi"
    return "spoofed"


def _build_sensor_row(raw_row: Dict[str, Any]) -> Dict[str, float]:
    # Use onboard/raw CSV values only. Do not use observed GPS latitude/longitude here.
    dt = _as_float(raw_row.get("dt_seconds"), 1.0 / max(1, PLAYBACK_HZ))
    if dt <= 0.0 or not math.isfinite(dt):
        dt = 1.0 / max(1, PLAYBACK_HZ)

    return {
        "baro_altitude_m": _as_float(raw_row.get("baro_altitude_m"), raw_row.get("altitude_m", 0.0)),
        "ground_speed_ms": _as_float(raw_row.get("ground_speed_ms"), raw_row.get("true_airspeed_ms", 0.0)),
        "true_airspeed_ms": _as_float(raw_row.get("true_airspeed_ms"), raw_row.get("ground_speed_ms", 0.0)),
        "vertical_speed_ms": _as_float(raw_row.get("vertical_speed_ms"), 0.0),
        "heading_deg": _as_float(raw_row.get("heading_deg"), 0.0),
        "pitch_deg": _as_float(raw_row.get("pitch_deg"), 0.0),
        "roll_deg": _as_float(raw_row.get("roll_deg"), 0.0),
        "yaw_rate_degs": _as_float(raw_row.get("yaw_rate_degs"), 0.0),
        "angle_of_attack_deg": _as_float(raw_row.get("angle_of_attack_deg"), _DEFAULTS["angle_of_attack_deg"]),
        "sideslip_deg": _as_float(raw_row.get("sideslip_deg"), _DEFAULTS["sideslip_deg"]),
        "throttle_pct": _as_float(raw_row.get("throttle_pct"), 0.0),
        "elevator_deg": _as_float(raw_row.get("elevator_deg"), 0.0),
        "aileron_deg": _as_float(raw_row.get("aileron_deg"), 0.0),
        "rudder_deg": _as_float(raw_row.get("rudder_deg"), 0.0),
        "air_density_kgm3": _as_float(raw_row.get("air_density_kgm3"), _DEFAULTS["air_density_kgm3"]),
        "mach": _as_float(raw_row.get("mach"), 0.0),
        "n1_engine0_pct": _as_float(raw_row.get("n1_engine0_pct"), _DEFAULTS["n1_engine0_pct"]),
        "thrust_lbs_total": _as_float(raw_row.get("thrust_lbs_total"), _DEFAULTS["thrust_lbs_total"]),
        "load_factor_nz": _as_float(raw_row.get("load_factor_nz"), 1.0),
        "dt_seconds": dt,
    }


def _make_filter(gps_row: Dict[str, Any]) -> HybridGatedEKF:
    return HybridGatedEKF(
        initial_lat_deg=_as_float(gps_row.get("lat"), gps_row.get("truth_lat", 0.0)),
        initial_lon_deg=_as_float(gps_row.get("lon"), gps_row.get("truth_lon", 0.0)),
        initial_alt_m=_as_float(gps_row.get("alt"), gps_row.get("truth_alt", 0.0)),
        config=GatedEKFConfig(
            detection_threshold=float(MAHAL_THRESHOLD),
            # Wider uncertainty prevents clean route/surrogate mismatch
            # from becoming immediate false positives while still rejecting large attacks.
            gps_horizontal_std_m=35.0,
            gps_altitude_std_m=20.0,
            process_horizontal_std_m=35.0,
            process_altitude_std_m=8.0,
            process_velocity_std_mps=5.0,
            hard_reject_horizontal_m=180.0,
            hard_reject_altitude_m=100.0,
        ),
    )


def _seed_surrogate_state(gps_row: Dict[str, Any]) -> None:
    """Anchor the standalone surrogate track to a trusted position sample."""
    global _SURROGATE_STATE
    _SURROGATE_STATE = np.array(
        [
            _as_float(gps_row.get("lat"), gps_row.get("truth_lat", 0.0)),
            _as_float(gps_row.get("lon"), gps_row.get("truth_lon", 0.0)),
            _as_float(gps_row.get("alt"), gps_row.get("truth_alt", 0.0)),
        ],
        dtype=float,
    )


def _predict_surrogate_only(sensor_row: Dict[str, float]) -> np.ndarray:
    """Advance the surrogate-only path without any EKF or GPS correction."""
    global _SURROGATE_PREDICTOR, _SURROGATE_STATE

    if _SURROGATE_PREDICTOR is None:
        _SURROGATE_PREDICTOR = SurrogatePredictor()
    if _SURROGATE_STATE is None:
        raise RuntimeError("Standalone surrogate state has not been initialised.")

    delta = np.asarray(_SURROGATE_PREDICTOR.predict_delta(sensor_row), dtype=float).reshape(3)
    next_state = _SURROGATE_STATE.copy()
    lat_deg = float(next_state[0])
    next_state[0] += float(delta[0]) / 111_320.0
    next_state[1] += float(delta[1]) / max(111_320.0 * math.cos(math.radians(lat_deg)), 1e-6)
    next_state[2] += float(delta[2])
    _SURROGATE_STATE = next_state
    return next_state


def reset() -> None:
    """Reset the persistent filter instance. Useful during manual testing."""
    global _EKF, _SURROGATE_PREDICTOR, _SURROGATE_STATE, _PREVIOUS_RAW, _PREVIOUS_GPS, _LAST_SCENARIO
    _EKF = None
    _SURROGATE_PREDICTOR = None
    _SURROGATE_STATE = None
    _PREVIOUS_RAW = None
    _PREVIOUS_GPS = None
    _LAST_SCENARIO = "clean"


def _initialised_output(gps_row: Dict[str, Any], reason: str = "initialised") -> Dict[str, Any]:
    """Return a safe, non-detection output while the filter is being seeded."""
    return {
        "lat": _as_float(gps_row.get("lat")),
        "lon": _as_float(gps_row.get("lon")),
        "alt": _as_float(gps_row.get("alt")),
        "mahal": 0.0,
        "detected": False,
        "gps_update_used": True,
        "fallback_active": False,
        "innovation_horizontal_m": 0.0,
        "rejected_reason": reason,
        "surrogate_lat": _as_float(gps_row.get("lat")),
        "surrogate_lon": _as_float(gps_row.get("lon")),
        "surrogate_alt": _as_float(gps_row.get("alt")),
        "timestamp": gps_row.get("timestamp"),
    }


def _seed_filter_from_clean_gps(gps_row: Dict[str, Any], raw_row: Dict[str, Any], scenario: str) -> Dict[str, Any]:
    """Anchor the EKF to the current clean GPS sample and clear fallback state."""
    global _EKF, _PREVIOUS_RAW, _PREVIOUS_GPS, _LAST_SCENARIO
    _EKF = _make_filter(gps_row)
    _seed_surrogate_state(gps_row)
    _PREVIOUS_RAW = dict(raw_row)
    _PREVIOUS_GPS = dict(gps_row)
    _LAST_SCENARIO = scenario
    return _initialised_output(gps_row, reason="clean_reacquired")


def update(gps_row: Dict[str, Any], raw_row: Dict[str, Any], _state=None) -> Dict[str, Any]:
    """
    Called once per dashboard playback tick by Dashboard/integration.py.

    Important alignment rule:
    previous raw/onboard sensors predict movement to the current GPS observation.
    That avoids comparing row i prediction with row i GPS.
    """
    global _EKF, _PREVIOUS_RAW, _PREVIOUS_GPS, _LAST_SCENARIO

    scenario = _scenario_key(gps_row)

    # Manual recovery behaviour:
    # When the dashboard switches from an attack mode back to Clean, the GPS
    # observation legitimately snaps from spoofed coordinates back to clean
    # coordinates. If we compare that snap-back against the old fallback state,
    # it can look like another spoofing event and create a false positive.
    # Clean mode means the operator is deliberately re-acquiring trusted GNSS,
    # so seed the EKF on the current clean sample and clear fallback state.
    if _EKF is not None and scenario == "clean" and _LAST_SCENARIO != "clean":
        return _seed_filter_from_clean_gps(gps_row, raw_row, scenario)

    # Reset when the CSV loops or the route discontinuity is huge.
    if _EKF is not None and _PREVIOUS_GPS is not None:
        jump_m = haversine_m(
            _as_float(_PREVIOUS_GPS.get("truth_lat", _PREVIOUS_GPS.get("lat"))),
            _as_float(_PREVIOUS_GPS.get("truth_lon", _PREVIOUS_GPS.get("lon"))),
            _as_float(gps_row.get("truth_lat", gps_row.get("lat"))),
            _as_float(gps_row.get("truth_lon", gps_row.get("lon"))),
        )
        if jump_m > 50_000:
            reset()

    if _EKF is None:
        return _seed_filter_from_clean_gps(gps_row, raw_row, scenario)

    sensor_row = _build_sensor_row(_PREVIOUS_RAW or raw_row)
    surrogate_state = _predict_surrogate_only(sensor_row)
    gps_observation = [
        _as_float(gps_row.get("lat")),
        _as_float(gps_row.get("lon")),
        _as_float(gps_row.get("alt")),
    ]

    result = _EKF.step(sensor_row, gps_observation, timestamp=gps_row.get("timestamp"))
    d = result.diagnostics

    _PREVIOUS_RAW = dict(raw_row)
    _PREVIOUS_GPS = dict(gps_row)
    _LAST_SCENARIO = scenario

    return {
        "lat": result.lat_deg,
        "lon": result.lon_deg,
        "alt": result.alt_m,
        "mahal": d.mahalanobis_distance,
        "detected": d.spoofing_flag,
        "gps_update_used": d.gps_update_used,
        "fallback_active": d.fallback_active,
        "innovation_horizontal_m": d.innovation_horizontal_m,
        "rejected_reason": d.rejected_reason,
        "surrogate_lat": float(surrogate_state[0]),
        "surrogate_lon": float(surrogate_state[1]),
        "surrogate_alt": float(surrogate_state[2]),
        "surrogate_delta_north_m": d.surrogate_delta_north_m,
        "surrogate_delta_east_m": d.surrogate_delta_east_m,
        "surrogate_delta_alt_m": d.surrogate_delta_alt_m,
        "timestamp": gps_row.get("timestamp"),
    }
