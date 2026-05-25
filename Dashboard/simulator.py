"""
CSV playback and demo-flight simulation for the dashboard pipeline.
"""

import math
import time

import numpy as np
import pandas as pd

import shared_state as state
from config import (
    DATA_SOURCE,
    CSV_PATH, PLAYBACK_HZ,
    CCOL_LAT, CCOL_LON, CCOL_ALT_M, CCOL_BARO_ALT,
    CCOL_TAS, CCOL_GND_SPD, CCOL_VSPD, CCOL_HDG,
    CCOL_PITCH, CCOL_ROLL, CCOL_YAW_RATE,
    CCOL_THROTTLE, CCOL_ELEVATOR, CCOL_AILERON, CCOL_RUDDER,
    CCOL_MACH, CCOL_LOAD_FACTOR, CUSTOM_COLS,
    CCOL_SPOOF_ACTIVE, CCOL_SPOOF_TYPE, CCOL_SPOOF_LAT_OFFSET,
    CCOL_SPOOF_LON_OFFSET, CCOL_SPOOF_ALT_OFFSET, CCOL_SPOOF_SPD_OFFSET,
    CCOL_SPOOF_HDG_OFFSET, CCOL_IRS_LAT, CCOL_IRS_LON, CCOL_IRS_ALT_M,
    CCOL_IRS_POS_ERROR_M, CCOL_IRS_PITCH, CCOL_IRS_ROLL,
    CCOL_IRS_TRUE_HEADING, CCOL_IRS_GROUNDSPEED, CCOL_IRS_VERTICAL_SPEED,
    COL_LAT, COL_LON, COL_ALT_FT,
    COL_AIRSPEED, COL_PITCH, COL_ROLL, COL_HEADING, COL_VSPEED_FPS,
    EKF_INPUT, IRS_INPUT, SPOOF_INPUT,
    EKF_FUNCTION, IRS_FUNCTION, SPOOF_FUNCTION,
    MAHAL_THRESHOLD,
)
from integration import call_component
from utils import move_coord, randn, haversine_m


# ─────────────────────────────────────────────────────────────────────────────
# CSV PLAYBACK STATE
# ─────────────────────────────────────────────────────────────────────────────

_csv = {
    "df":      None,    # pandas DataFrame
    "row_idx": 0,       # current row pointer
    "loaded":  False,
    "format":  None,    # "custom" | "jsbsim"
    "total":   0,
}

DASHBOARD_EXPORT_COLS = [
    "true_latitude",
    "true_longitude",
    "true_altitude_m",
    "gps_latitude",
    "gps_longitude",
    "gps_altitude_m",
]


def _load_csv() -> bool:
    """
    Load the flight data CSV, auto-detect format (custom sensor vs JSBSim),
    and normalise all values to SI units / degrees.

    To use a different processed CSV with the same schema, update CSV_PATH in
    config.py. To use different column names, update the CCOL_* mappings there.

    Custom sensor format columns (directly usable):
      latitude, longitude, altitude_m, baro_altitude_m,
      true_airspeed_ms, ground_speed_ms, vertical_speed_ms,
      heading_deg, pitch_deg, roll_deg, yaw_rate_degs,
      throttle_pct, elevator_deg, aileron_deg, rudder_deg,
      mach, load_factor_nz  (+ metadata cols for raw tab)

    JSBSim format: columns use paths like position/lat-geod-deg; units are
    ft, radians, fps — converted here.

    Returns True on success, False if file not found or cols missing.
    """
    global _csv
    try:
        try:
            df = pd.read_csv(CSV_PATH)
        except Exception:
            df = pd.read_csv(CSV_PATH, skiprows=1)

        df.columns = [c.strip() for c in df.columns]

        # ── Auto-detect format ────────────────────────────────────────────────
        if all(c in df.columns for c in DASHBOARD_EXPORT_COLS):
            fmt = "dashboard_export"
            print(f"[simulator] Detected dashboard export CSV format")
            _normalise_dashboard_export(df)
        elif all(c in df.columns for c in CUSTOM_COLS):
            fmt = "custom"
            print(f"[simulator] Detected custom sensor CSV format")
            _normalise_custom(df)
        elif COL_LAT in df.columns and COL_LON in df.columns:
            fmt = "jsbsim"
            print(f"[simulator] Detected JSBSim CSV format")
            _normalise_jsbsim(df)
        else:
            print(f"[simulator] ⚠  Cannot detect CSV format.")
            print(f"[simulator]    Expected one of: {DASHBOARD_EXPORT_COLS}, {CUSTOM_COLS}, or {[COL_LAT, COL_LON]}")
            print(f"[simulator]    Available: {list(df.columns[:10])}")
            return False

        df = df.dropna(subset=["_lat", "_lon"]).reset_index(drop=True)
        if len(df) == 0:
            print("[simulator] ⚠  CSV has no valid rows after dropna.")
            return False

        _csv["df"]     = df
        _csv["row_idx"]= 0
        _csv["loaded"] = True
        _csv["format"] = fmt
        _csv["total"]  = len(df)
        state.kpi["total_rows"] = len(df)

        dur = len(df) / PLAYBACK_HZ
        print(f"[simulator] CSV loaded: {CSV_PATH}")
        print(f"[simulator]   {len(df)} rows @ {PLAYBACK_HZ} Hz = {dur:.0f}s flight data")
        print(f"[simulator]   Format: {fmt}")
        return True

    except FileNotFoundError:
        print(f"[simulator] ⚠  CSV not found: '{CSV_PATH}'")
        print(f"[simulator]    Set CSV_PATH in config.py to your file path.")
        return False
    except Exception as e:
        print(f"[simulator] ⚠  Failed to load CSV: {e}")
        return False


def _normalise_custom(df: pd.DataFrame) -> None:
    """Map custom sensor CSV columns to internal _* names. Values already in SI/degrees."""
    def _safe(col, default=0.0):
        return df[col].astype(float) if col in df.columns else default

    def _bool_series(col):
        if col not in df.columns:
            return pd.Series(False, index=df.index)
        return df[col].astype(str).str.strip().str.lower().isin(
            ["true", "1", "yes", "y", "on"]
        )

    df["_gps_lat"]      = df[CCOL_LAT].astype(float)
    df["_gps_lon"]      = df[CCOL_LON].astype(float)
    df["_gps_alt_m"]    = df[CCOL_ALT_M].astype(float)
    df["_lat"]          = df["_gps_lat"]
    df["_lon"]          = df["_gps_lon"]
    df["_alt_m"]        = df["_gps_alt_m"]
    df["_baro_alt"]     = _safe(CCOL_BARO_ALT, df[CCOL_ALT_M].astype(float))
    df["_airspeed_ms"]  = _safe(CCOL_TAS, 0.0)          # true airspeed m/s
    df["_gnd_spd_ms"]   = _safe(CCOL_GND_SPD, 0.0)
    df["_vspeed_ms"]    = _safe(CCOL_VSPD, 0.0)
    df["_hdg_deg"]      = _safe(CCOL_HDG, 0.0)
    df["_pitch_deg"]    = _safe(CCOL_PITCH, 0.0)
    df["_roll_deg"]     = _safe(CCOL_ROLL, 0.0)
    df["_yaw_rate"]     = _safe(CCOL_YAW_RATE, 0.0)
    df["_throttle"]     = _safe(CCOL_THROTTLE, 0.0)
    df["_elevator"]     = _safe(CCOL_ELEVATOR, 0.0)
    df["_aileron"]      = _safe(CCOL_AILERON, 0.0)
    df["_rudder"]       = _safe(CCOL_RUDDER, 0.0)
    df["_mach"]         = _safe(CCOL_MACH, 0.0)
    df["_load_factor"]  = _safe(CCOL_LOAD_FACTOR, 1.0)
    df["_spoof_active"] = _bool_series(CCOL_SPOOF_ACTIVE)
    df["_spoof_type"]   = (
        df[CCOL_SPOOF_TYPE].astype(str)
        if CCOL_SPOOF_TYPE in df.columns else "NONE"
    )
    df["_gps_spd_ms"]   = df["_airspeed_ms"]
    df["_gps_hdg_deg"]  = df["_hdg_deg"]
    if "dt_seconds" in df.columns:
        df["_dt_seconds"] = pd.to_numeric(df["dt_seconds"], errors="coerce").fillna(1.0 / max(1, PLAYBACK_HZ))
    elif "timestamp" in df.columns:
        numeric_timestamp = pd.to_numeric(df["timestamp"], errors="coerce")
        if numeric_timestamp.notna().all():
            dt = numeric_timestamp.diff().shift(-1)
        else:
            parsed_timestamp = pd.to_datetime(df["timestamp"], errors="coerce")
            dt = parsed_timestamp.diff().dt.total_seconds().shift(-1)
        df["_dt_seconds"] = dt.fillna(1.0 / max(1, PLAYBACK_HZ)).clip(lower=1e-6)
    else:
        df["_dt_seconds"] = 1.0 / max(1, PLAYBACK_HZ)
    df["_irs_lat"]      = _safe(CCOL_IRS_LAT, df["_lat"])
    df["_irs_lon"]      = _safe(CCOL_IRS_LON, df["_lon"])
    df["_irs_alt_m"]    = _safe(CCOL_IRS_ALT_M, df["_alt_m"])
    df["_irs_error_m"]  = _safe(CCOL_IRS_POS_ERROR_M, 0.0)
    df["_irs_pitch"]    = _safe(CCOL_IRS_PITCH, df["_pitch_deg"])
    df["_irs_roll"]     = _safe(CCOL_IRS_ROLL, df["_roll_deg"])
    df["_irs_hdg_deg"]  = _safe(CCOL_IRS_TRUE_HEADING, df["_hdg_deg"])
    df["_irs_gnd_spd_ms"] = _safe(CCOL_IRS_GROUNDSPEED, df["_gnd_spd_ms"])
    df["_irs_vspeed_ms"] = _safe(CCOL_IRS_VERTICAL_SPEED, df["_vspeed_ms"])

    if CCOL_SPOOF_LAT_OFFSET in df.columns:
        df.loc[df["_spoof_active"], "_lat"] = (
            df.loc[df["_spoof_active"], "_gps_lat"]
            - df.loc[df["_spoof_active"], CCOL_SPOOF_LAT_OFFSET].astype(float)
        )
    if CCOL_SPOOF_LON_OFFSET in df.columns:
        df.loc[df["_spoof_active"], "_lon"] = (
            df.loc[df["_spoof_active"], "_gps_lon"]
            - df.loc[df["_spoof_active"], CCOL_SPOOF_LON_OFFSET].astype(float)
        )
    if CCOL_SPOOF_ALT_OFFSET in df.columns:
        df.loc[df["_spoof_active"], "_alt_m"] = (
            df.loc[df["_spoof_active"], "_gps_alt_m"]
            - df.loc[df["_spoof_active"], CCOL_SPOOF_ALT_OFFSET].astype(float)
        )
    if CCOL_SPOOF_SPD_OFFSET in df.columns:
        df.loc[df["_spoof_active"], "_gps_spd_ms"] = (
            df.loc[df["_spoof_active"], "_airspeed_ms"]
            + df.loc[df["_spoof_active"], CCOL_SPOOF_SPD_OFFSET].astype(float)
        )
    if CCOL_SPOOF_HDG_OFFSET in df.columns:
        df.loc[df["_spoof_active"], "_gps_hdg_deg"] = (
            df.loc[df["_spoof_active"], "_hdg_deg"]
            + df.loc[df["_spoof_active"], CCOL_SPOOF_HDG_OFFSET].astype(float)
        )
    # Airspeed in kts for GPS dict compatibility
    df["_airspeed_kts"] = df["_airspeed_ms"] * 1.94384
    df["_gps_spd_kts"]  = df["_gps_spd_ms"] * 1.94384


def _normalise_dashboard_export(df: pd.DataFrame) -> None:
    """Map true/gps/spoofed/irs dashboard exports to the internal CSV contract."""
    def _numeric(col, default=0.0):
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
        if isinstance(default, pd.Series):
            return default.copy()
        return pd.Series(float(default), index=df.index)

    def _bool_series(col):
        if col not in df.columns:
            return pd.Series(False, index=df.index)
        return df[col].astype(str).str.strip().str.lower().isin(
            ["true", "1", "yes", "y", "on"]
        )

    def _label_active(col):
        if col not in df.columns:
            return pd.Series(False, index=df.index)
        labels = df[col].astype(str).str.strip().str.lower()
        return ~labels.isin(["", "none", "nan", "clean", "clean_variant2_heading_real_irs"])

    def _dt_seconds():
        fallback = 1.0 / max(1, PLAYBACK_HZ)
        if "dt_seconds" in df.columns:
            return pd.to_numeric(df["dt_seconds"], errors="coerce").fillna(fallback).clip(lower=1e-6)
        if "timestamp" not in df.columns:
            return pd.Series(fallback, index=df.index)

        numeric_timestamp = pd.to_numeric(df["timestamp"], errors="coerce")
        if numeric_timestamp.notna().all():
            dt = numeric_timestamp.diff().shift(-1)
        else:
            parsed_timestamp = pd.to_datetime(df["timestamp"], errors="coerce")
            dt = parsed_timestamp.diff().dt.total_seconds().shift(-1)
        return dt.ffill().fillna(fallback).clip(lower=1e-6)

    df["_lat"] = _numeric("true_latitude").ffill().bfill()
    df["_lon"] = _numeric("true_longitude").ffill().bfill()
    df["_alt_m"] = _numeric("true_altitude_m").ffill().bfill()
    df["_dt_seconds"] = _dt_seconds()

    gps_lat = _numeric("gps_latitude", df["_lat"]).fillna(df["_lat"])
    gps_lon = _numeric("gps_longitude", df["_lon"]).fillna(df["_lon"])
    gps_alt = _numeric("gps_altitude_m", df["_alt_m"]).fillna(df["_alt_m"])
    spoof_lat = _numeric("spoofed_latitude", gps_lat).fillna(gps_lat)
    spoof_lon = _numeric("spoofed_longitude", gps_lon).fillna(gps_lon)
    spoof_alt = _numeric("spoofed_altitude_m", gps_alt).fillna(gps_alt)

    gps_error = _numeric("gps_error_m", 0.0).fillna(0.0)
    spoof_type_active = pd.Series(False, index=df.index)
    if "spoofing_type" in df.columns:
        spoof_type_active = _label_active("spoofing_type")
    df["_spoof_active"] = (
        _bool_series("spoofing_active")
        | _label_active("attack_type")
        | spoof_type_active
        | (gps_error > 1.0)
    )
    df["_spoof_type"] = (
        df["spoofing_type"].astype(str)
        if "spoofing_type" in df.columns
        else df.get("attack_type", pd.Series("NONE", index=df.index)).astype(str)
    )

    df["_gps_lat"] = gps_lat
    df["_gps_lon"] = gps_lon
    df["_gps_alt_m"] = gps_alt
    df.loc[df["_spoof_active"], "_gps_lat"] = spoof_lat[df["_spoof_active"]]
    df.loc[df["_spoof_active"], "_gps_lon"] = spoof_lon[df["_spoof_active"]]
    df.loc[df["_spoof_active"], "_gps_alt_m"] = spoof_alt[df["_spoof_active"]]

    next_lat = df["_lat"].shift(-1)
    next_lon = df["_lon"].shift(-1)
    next_alt = df["_alt_m"].shift(-1)
    dt = df["_dt_seconds"]
    north_m = ((next_lat - df["_lat"]) * 111_320.0).ffill().fillna(0.0)
    east_m = (
        (next_lon - df["_lon"])
        * 111_320.0
        * np.cos(np.radians(df["_lat"]))
    ).ffill().fillna(0.0)
    alt_delta_m = (next_alt - df["_alt_m"]).ffill().fillna(0.0)
    derived_ground_speed = np.hypot(north_m, east_m) / dt
    derived_heading = (np.degrees(np.arctan2(east_m, north_m)) + 360.0) % 360.0
    derived_vspeed = alt_delta_m / dt
    derived_pitch = np.degrees(
        np.arctan2(derived_vspeed, derived_ground_speed.replace(0.0, np.nan))
    ).fillna(0.0)

    df["_baro_alt"] = _numeric("baro_altitude_m", df["_alt_m"]).fillna(df["_alt_m"])
    df["_gnd_spd_ms"] = _numeric("ground_speed_ms", derived_ground_speed).fillna(derived_ground_speed)
    df["_airspeed_ms"] = _numeric("true_airspeed_ms", df["_gnd_spd_ms"]).fillna(df["_gnd_spd_ms"])
    df["_vspeed_ms"] = _numeric("vertical_speed_ms", derived_vspeed).fillna(derived_vspeed)
    df["_hdg_deg"] = _numeric("heading_deg", derived_heading).fillna(derived_heading)
    df["_pitch_deg"] = _numeric("pitch_deg", derived_pitch).fillna(derived_pitch)
    df["_roll_deg"] = _numeric("roll_deg", 0.0).fillna(0.0)
    df["_yaw_rate"] = _numeric("yaw_rate_degs", 0.0).fillna(0.0)
    df["_throttle"] = _numeric("throttle_pct", 0.0).fillna(0.0)
    df["_elevator"] = _numeric("elevator_deg", 0.0).fillna(0.0)
    df["_aileron"] = _numeric("aileron_deg", 0.0).fillna(0.0)
    df["_rudder"] = _numeric("rudder_deg", 0.0).fillna(0.0)
    df["_mach"] = _numeric("mach", 0.0).fillna(0.0)
    df["_load_factor"] = _numeric("load_factor_nz", 1.0).fillna(1.0)
    df["_gps_spd_ms"] = df["_airspeed_ms"]
    df["_gps_hdg_deg"] = df["_hdg_deg"]
    df["_airspeed_kts"] = df["_airspeed_ms"] * 1.94384
    df["_gps_spd_kts"] = df["_gps_spd_ms"] * 1.94384

    df["_irs_lat"] = _numeric("irs_latitude", df["_lat"]).fillna(df["_lat"])
    df["_irs_lon"] = _numeric("irs_longitude", df["_lon"]).fillna(df["_lon"])
    df["_irs_alt_m"] = _numeric("irs_altitude_m", df["_alt_m"]).fillna(df["_alt_m"])
    df["_irs_error_m"] = _numeric("irs_error_m", _numeric(CCOL_IRS_POS_ERROR_M, 0.0)).fillna(0.0)
    df["_irs_pitch"] = _numeric(CCOL_IRS_PITCH, df["_pitch_deg"]).fillna(df["_pitch_deg"])
    df["_irs_roll"] = _numeric(CCOL_IRS_ROLL, df["_roll_deg"]).fillna(df["_roll_deg"])
    df["_irs_hdg_deg"] = _numeric(CCOL_IRS_TRUE_HEADING, df["_hdg_deg"]).fillna(df["_hdg_deg"])
    df["_irs_gnd_spd_ms"] = _numeric(CCOL_IRS_GROUNDSPEED, df["_gnd_spd_ms"]).fillna(df["_gnd_spd_ms"])
    df["_irs_vspeed_ms"] = _numeric(CCOL_IRS_VERTICAL_SPEED, df["_vspeed_ms"]).fillna(df["_vspeed_ms"])


def _normalise_jsbsim(df: pd.DataFrame) -> None:
    """Convert JSBSim ft/rad/fps columns to internal _* names in SI/degrees."""
    def _safe(col, default=0.0):
        return df[col].astype(float) if col in df.columns else default

    df["_lat"]          = df[COL_LAT].astype(float)
    df["_lon"]          = df[COL_LON].astype(float)
    df["_alt_m"]        = df[COL_ALT_FT].astype(float) * 0.3048
    df["_baro_alt"]     = df["_alt_m"]
    df["_airspeed_kts"] = _safe(COL_AIRSPEED, 0.0)
    df["_airspeed_ms"]  = df["_airspeed_kts"] * 0.514444
    df["_gnd_spd_ms"]   = df["_airspeed_ms"]   # proxy
    df["_vspeed_ms"]    = _safe(COL_VSPEED_FPS, 0.0) * 0.3048
    df["_hdg_deg"]      = np.degrees(_safe(COL_HEADING, 0.0))
    df["_pitch_deg"]    = np.degrees(_safe(COL_PITCH, 0.0))
    df["_roll_deg"]     = np.degrees(_safe(COL_ROLL, 0.0))
    df["_yaw_rate"]     = 0.0
    df["_throttle"]     = 0.0
    df["_elevator"]     = 0.0
    df["_aileron"]      = 0.0
    df["_rudder"]       = 0.0
    df["_mach"]         = 0.0
    df["_load_factor"]  = 1.0
    df["_spoof_active"] = False
    df["_spoof_type"]   = "NONE"
    df["_gps_lat"]      = df["_lat"]
    df["_gps_lon"]      = df["_lon"]
    df["_gps_alt_m"]    = df["_alt_m"]
    df["_gps_spd_ms"]   = df["_airspeed_ms"]
    df["_gps_spd_kts"]  = df["_airspeed_kts"]
    df["_gps_hdg_deg"]  = df["_hdg_deg"]
    df["_dt_seconds"]   = 1.0 / max(1, PLAYBACK_HZ)
    df["_irs_lat"]      = df["_lat"]
    df["_irs_lon"]      = df["_lon"]
    df["_irs_alt_m"]    = df["_alt_m"]
    df["_irs_error_m"]  = 0.0
    df["_irs_pitch"]    = df["_pitch_deg"]
    df["_irs_roll"]     = df["_roll_deg"]
    df["_irs_hdg_deg"]  = df["_hdg_deg"]
    df["_irs_gnd_spd_ms"] = df["_gnd_spd_ms"]
    df["_irs_vspeed_ms"] = df["_vspeed_ms"]


def _row_to_gps(row) -> dict:
    """Convert a normalised DataFrame row to a GPS_QUEUE dict.

    lat/lon are the observed GPS coordinates. truth_lat/truth_lon keep the
    absolute-truth CSV position available when spoofing switches GPS away from it.
    """
    spoofing_active = bool(row.get("_spoof_active", False))
    return {
        "lat":          float(row["_gps_lat"]),
        "lon":          float(row["_gps_lon"]),
        "alt":          float(row["_gps_alt_m"]),
        "truth_lat":    float(row["_lat"]),
        "truth_lon":    float(row["_lon"]),
        "truth_alt":    float(row["_alt_m"]),
        "airspeed_kts": float(row["_gps_spd_kts"]),
        "airspeed_ms":  float(row["_gps_spd_ms"]),
        "pitch_deg":    float(row["_pitch_deg"]),
        "roll_deg":     float(row["_roll_deg"]),
        "yaw_deg":      float(row["_gps_hdg_deg"]),
        "baro_alt":     float(row["_baro_alt"]),
        "vspeed_ms":    float(row["_vspeed_ms"]),
        "spoofing_active": spoofing_active,
        "spoofing_type": str(row.get("_spoof_type", "NONE")),
        "irs_lat":      float(row["_irs_lat"]),
        "irs_lon":      float(row["_irs_lon"]),
        "irs_alt":      float(row["_irs_alt_m"]),
        "irs_error_m":  float(row["_irs_error_m"]),
        "irs_pitch_deg": float(row["_irs_pitch"]),
        "irs_roll_deg": float(row["_irs_roll"]),
        "irs_yaw_deg":  float(row["_irs_hdg_deg"]),
        "irs_groundspeed_ms": float(row["_irs_gnd_spd_ms"]),
        "irs_vertical_speed_ms": float(row["_irs_vspeed_ms"]),
        "timestamp":    time.time(),
    }


def _row_to_raw(row) -> dict:
    """
    Build a raw sensor snapshot dict for the Raw Sensor Data tab.
    Includes all available columns from the row; falls back to N/A where absent.
    """
    def _v(col, precision=3):
        try:
            v = row[col]
            if hasattr(v, 'item'):  # numpy scalar → python scalar
                v = v.item()
            return round(float(v), precision) if not pd.isna(v) else "N/A"
        except Exception:
            return "N/A"

    # Always available
    snap = {
        "latitude":          _v("_lat", 6),
        "longitude":         _v("_lon", 6),
        "altitude_m":        _v("_alt_m", 1),
        "baro_altitude_m":   _v("_baro_alt", 1),
        "true_airspeed_ms":  _v("_airspeed_ms", 2),
        "ground_speed_ms":   _v("_gnd_spd_ms", 2),
        "vertical_speed_ms": _v("_vspeed_ms", 2),
        "heading_deg":       _v("_hdg_deg", 1),
        "pitch_deg":         _v("_pitch_deg", 2),
        "roll_deg":          _v("_roll_deg", 2),
        "yaw_rate_degs":     _v("_yaw_rate", 2),
        "throttle_pct":      _v("_throttle", 1),
        "elevator_deg":      _v("_elevator", 2),
        "aileron_deg":       _v("_aileron", 2),
        "rudder_deg":        _v("_rudder", 2),
        "mach":              _v("_mach", 4),
        "load_factor_nz":    _v("_load_factor", 3),
        "dt_seconds":        _v("_dt_seconds", 4),
        "gps_latitude":      _v("_gps_lat", 6),
        "gps_longitude":     _v("_gps_lon", 6),
        "gps_altitude_m":    _v("_gps_alt_m", 1),
        "spoofing_active":   bool(row.get("_spoof_active", False)),
        "spoofing_type":     str(row.get("_spoof_type", "NONE")),
    }
    # Optional metadata columns (shown if present)
    for col in ["angle_of_attack_deg", "sideslip_deg", "air_density_kgm3",
                "n1_engine0_pct", "thrust_lbs_total", "on_ground",
                "squawk", "data_source", "route", "source_file",
                "scenario_type", "attack_type", "true_latitude",
                "true_longitude", "true_altitude_m", "spoofed_latitude",
                "spoofed_longitude", "spoofed_altitude_m",
                "surrogate_latitude", "surrogate_longitude",
                "surrogate_altitude_m", "gps_error_m",
                "surrogate_error_m", "irs_error_m",
                "irs_latitude", "irs_longitude",
                "irs_altitude_m", "irs_pos_error_m", "irs_drift_nm",
                "irs_hdg_error_deg", "gps_irs_lat_diff_deg",
                "gps_irs_lon_diff_deg", "gps_irs_alt_diff_m",
                "gps_irs_spd_diff_ms", "gps_irs_hdg_diff_deg",
                "spoofing_intensity", "spoof_lat_offset_deg",
                "spoof_lon_offset_deg", "spoof_alt_offset_m",
                "spoof_spd_offset_ms", "spoof_hdg_offset_deg"]:
        if col in row.index:
            snap[col] = _v(col)

    # Preserve any additional CSV columns verbatim so dashboard-export variants
    # do not lose metadata just because they were not hard-coded above.
    for col in row.index:
        if str(col).startswith("_") or col in snap:
            continue
        snap[col] = _v(col)
    return snap


def _sync_raw_snapshot_with_gps(raw_snap: dict, gps_row: dict) -> dict:
    """
    Mirror the live observed GPS/spoof state into the raw snapshot shown in the UI.

    The onboard truth/IRS channels remain the clean CSV values; only the
    displayed GNSS observation fields are updated to match the current row after
    any live dashboard spoof injection.
    """
    snap = dict(raw_snap)
    observed_lat = round(float(gps_row.get("lat", 0.0)), 6)
    observed_lon = round(float(gps_row.get("lon", 0.0)), 6)
    observed_alt = round(float(gps_row.get("alt", 0.0)), 1)
    spoofing_active = bool(gps_row.get("spoofing_active", False))
    spoofing_type = str(gps_row.get("spoofing_type", "NONE"))

    snap["gps_latitude"] = observed_lat
    snap["gps_longitude"] = observed_lon
    snap["gps_altitude_m"] = observed_alt
    snap["spoofing_active"] = spoofing_active
    snap["spoofing_type"] = spoofing_type

    if spoofing_active:
        snap["spoofed_latitude"] = observed_lat
        snap["spoofed_longitude"] = observed_lon
        snap["spoofed_altitude_m"] = observed_alt
        snap["attack_type"] = spoofing_type

    return snap


def _get_next_row() -> tuple:
    """
    Advance cursor by exactly one row, return (gps_dict, raw_dict, row_index).
    Playback speed is controlled by ingestion loop timing, not row skipping.
    Wraps to start when end of file is reached.
    """
    df      = _csv["df"]
    idx     = _csv["row_idx"]

    if idx >= len(df):
        idx = 0
        print("[simulator] CSV looped back to start.")

    row = df.iloc[idx]
    gps = _row_to_gps(row)
    raw = _row_to_raw(row)

    _csv["row_idx"] = min(idx + 1, len(df))
    return gps, raw, idx


def _put_latest(q, item) -> None:
    """Best-effort queue publish used for live integration points."""
    try:
        q.put(item, block=False)
    except Exception:
        pass


def _publish_component_inputs(gps_row: dict, raw_snap: dict) -> None:
    """Publish the latest normalized row to dedicated module input queues."""
    packet = {
        "gps": dict(gps_row),
        "raw": dict(raw_snap),
        "timestamp": time.time(),
    }
    _put_latest(state.EKF_INPUT_QUEUE, packet)
    _put_latest(state.IRS_INPUT_QUEUE, packet)
    _put_latest(state.SPOOF_INPUT_QUEUE, packet)


def _call_function_components(gps_row: dict, raw_snap: dict) -> None:
    """Run configured real component functions, if enabled."""
    if EKF_INPUT == "function":
        call_component("EKF", EKF_FUNCTION, state.EKF_QUEUE, gps_row, raw_snap)
    if IRS_INPUT == "function":
        call_component("IRS", IRS_FUNCTION, state.IRS_QUEUE, gps_row, raw_snap)
    if SPOOF_INPUT == "function":
        call_component("SPOOF", SPOOF_FUNCTION, state.SPOOF_QUEUE, gps_row, raw_snap)


# ─────────────────────────────────────────────────────────────────────────────
# DEMO SYNTHETIC FLIGHT
# ─────────────────────────────────────────────────────────────────────────────

_demo_state = {
    "lat":   -27.47,
    "lon":   153.02,
    "alt":   8500.0,
    "hdg":   45.0,
    "speed": 133.0,    # m/s cruise
    "tick":  0,
    "t0":    time.time(),
    "scenario":          "clean",
    "spoof_start_tick":  None,
    "gps_lat_off":       0.0,
    "gps_lon_off":       0.0,
    "irs_lat_off":       0.0,
    "irs_lon_off":       0.0,
    "detections":        0,
    "false_positives":   0,
    "spoofing_flagged":  False,
    "spoof_active_logged": False,
    "detection_tick":    None,
}

_IRS_DRIFT_RATE_M_PER_TICK = 0.62 * 1852.0 / 3600.0 / PLAYBACK_HZ
_IRS_DRIFT_HEADING_RAD     = 1.2


def reset_demo_state() -> None:
    """Reset demo/scenario state so each server start begins from scratch."""
    _demo_state.update({
        "lat":   -27.47,
        "lon":   153.02,
        "alt":   8500.0,
        "hdg":   45.0,
        "speed": 133.0,
        "tick":  0,
        "t0":    time.time(),
        "scenario":          "clean",
        "spoof_start_tick":  None,
        "gps_lat_off":       0.0,
        "gps_lon_off":       0.0,
        "irs_lat_off":       0.0,
        "irs_lon_off":       0.0,
        "detections":        0,
        "false_positives":   0,
        "spoofing_flagged":  False,
        "spoof_active_logged": False,
        "detection_tick":    None,
    })


def _demo_raw_sensor() -> dict:
    """Synthetic raw sensor values for demo mode."""
    s = _demo_state
    return {
        "latitude":          round(s["lat"], 6),
        "longitude":         round(s["lon"], 6),
        "altitude_m":        round(s["alt"], 1),
        "baro_altitude_m":   round(s["alt"] + randn() * 5, 1),
        "true_airspeed_ms":  round(s["speed"], 2),
        "ground_speed_ms":   round(s["speed"] * 0.97, 2),
        "vertical_speed_ms": round(randn() * 0.3, 2),
        "heading_deg":       round(s["hdg"], 1),
        "pitch_deg":         round(0.5 + randn() * 0.1, 2),
        "roll_deg":          round(randn() * 0.5, 2),
        "yaw_rate_degs":     round(randn() * 0.02, 3),
        "throttle_pct":      round(72.0 + randn() * 0.5, 1),
        "elevator_deg":      round(1.2 + randn() * 0.1, 2),
        "aileron_deg":       round(randn() * 0.05, 3),
        "rudder_deg":        round(randn() * 0.05, 3),
        "mach":              round(0.78 + randn() * 0.001, 4),
        "load_factor_nz":    round(1.0 + randn() * 0.01, 3),
        "on_ground":         False,
        "data_source":       "demo",
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TICK — called by ingestion.py at PLAYBACK_HZ * speed_mult
# ─────────────────────────────────────────────────────────────────────────────

def _scenario_from_spoof_type(spoofing_active: bool, spoofing_type: str) -> str:
    """Map dataset spoof labels onto the dashboard's scenario keys."""
    if not spoofing_active:
        return "clean"
    label = (spoofing_type or "").strip().lower().replace("_", "-")
    if "drift" in label:
        return "drift"
    if "multi" in label:
        return "multi"
    if "jump" in label or "step" in label:
        return "jump"
    return "spoofed"


def _inject_live_csv_spoof(gps_row: dict) -> dict:
    """
    Apply dashboard-selected spoofing to a clean CSV row.

    This is intentionally only applied to the observed GPS fields. The truth
    fields and raw onboard sensor snapshot remain clean, so the surrogate/EKF
    can compare clean physics against corrupted GNSS.
    """
    s = _demo_state
    scen = s.get("scenario", "clean")

    # If the selected mode is clean, leave the CSV row exactly as-is.
    if scen == "clean":
        gps_row["spoofing_active"] = bool(gps_row.get("spoofing_active", False))
        return gps_row

    if s.get("spoof_start_tick") is None:
        s["spoof_start_tick"] = s["tick"]

    start_tick = s.get("spoof_start_tick")
    if start_tick is None:
        start_tick = s["tick"]
    phase_ticks = max(0, s["tick"] - start_tick)
    truth_lat = float(gps_row.get("truth_lat", gps_row["lat"]))
    truth_lon = float(gps_row.get("truth_lon", gps_row["lon"]))
    truth_alt = float(gps_row.get("truth_alt", gps_row.get("alt", 0.0)))
    cos_lat = max(math.cos(math.radians(truth_lat)), 1e-6)

    lat_off_deg = 0.0
    lon_off_deg = 0.0
    alt_off_m = 0.0

    if scen == "drift":
        # Slow growing lateral error that keeps accumulating while the attack
        # remains armed.
        drift_m = phase_ticks * 1.2
        lat_off_deg = drift_m * 0.70 / 111_320.0
        lon_off_deg = drift_m * 0.70 / (111_320.0 * cos_lat)
        spoof_type = "gradual_drift"
    elif scen == "jump":
        # Immediate position jump after arming.
        if phase_ticks > 0:
            lat_off_deg = 500.0 / 111_320.0
            lon_off_deg = 300.0 / (111_320.0 * cos_lat)
        spoof_type = "step_jump"
    elif scen == "multi":
        # Multi-axis attack: north/east drift plus altitude corruption.
        north_m = min(800.0, phase_ticks * 2.5)
        east_m = min(600.0, phase_ticks * 1.8)
        alt_off_m = min(180.0, phase_ticks * 0.8)
        lat_off_deg = north_m / 111_320.0
        lon_off_deg = east_m / (111_320.0 * cos_lat)
        spoof_type = "multi_axis"
    else:
        # Generic spoof fallback for any future button label.
        lat_off_deg = 250.0 / 111_320.0
        lon_off_deg = 150.0 / (111_320.0 * cos_lat)
        spoof_type = "spoofed"

    gps_row["lat"] = truth_lat + lat_off_deg
    gps_row["lon"] = truth_lon + lon_off_deg
    gps_row["alt"] = truth_alt + alt_off_m
    gps_row["spoofing_active"] = True
    gps_row["spoofing_type"] = spoof_type

    # Keep these for the UI and compatibility with older dashboard fields.
    s["gps_lat_off"] = lat_off_deg
    s["gps_lon_off"] = lon_off_deg
    return gps_row


def simulator_tick() -> None:
    """
    Called by the ingestion loop at the configured playback rate.

    Row-by-row pipeline:
      1. Fetch one GPS dict from CSV (or generate demo position).
         CSV playback always consumes the next row; speed changes how often
         ingestion.py calls this function.
      2. Push GPS dict to GPS_QUEUE.
      3. Update raw_sensor snapshot in shared_state.
      4. Drive IRS / EKF / SPOOF demo stubs (bypassed when those inputs
         are set to "queue" and external modules are running).
    """
    s   = _demo_state
    s["tick"] += 1
    dt  = 1.0 / max(1, PLAYBACK_HZ)

    # ── TRUE POSITION ─────────────────────────────────────────────────────────
    if DATA_SOURCE == "csv" and _csv["loaded"]:
        gps_row, raw_snap, row_idx = _get_next_row()
        s["lat"] = gps_row["truth_lat"]
        s["lon"] = gps_row["truth_lon"]
        s["alt"] = gps_row["truth_alt"]

        # CSV files may already contain spoofed observations. If they do, the
        # file drives the scenario. If the CSV is clean, keep the user's
        # dashboard-selected scenario and inject spoofing live into GPS only.
        csv_has_spoof = bool(gps_row.get("spoofing_active", False))
        if csv_has_spoof:
            csv_scenario = _scenario_from_spoof_type(
                gps_row.get("spoofing_active", False),
                gps_row.get("spoofing_type", "NONE"),
            )
            if csv_scenario != s["scenario"]:
                s["scenario"] = csv_scenario
                s["gps_lat_off"] = gps_row["lat"] - gps_row["truth_lat"]
                s["gps_lon_off"] = gps_row["lon"] - gps_row["truth_lon"]
                s["spoofing_flagged"] = False
                s["spoof_active_logged"] = False
                s["detection_tick"] = None
                s["spoof_start_tick"] = s["tick"] if csv_scenario != "clean" else None
        else:
            gps_row = _inject_live_csv_spoof(gps_row)

        raw_snap = _sync_raw_snapshot_with_gps(raw_snap, gps_row)

        # Update progress counters
        with state._lock:
            state.raw_sensor = raw_snap
            state.kpi["row_index"] = row_idx
        try:
            state.GPS_QUEUE.put(gps_row, block=False)
        except Exception:
            pass
        current_gps = gps_row
        current_raw = raw_snap
    else:
        # Demo synthetic position
        hdg    = math.radians(s["hdg"])
        speed  = s["speed"]
        weave  = 0.018 * math.sin(s["tick"] * 0.025)
        north_m = speed * math.cos(hdg) * dt * (1 + weave)
        east_m  = speed * math.sin(hdg) * dt * (1 + weave)
        s["lat"], s["lon"] = move_coord(s["lat"], s["lon"], north_m, east_m)
        raw_snap = _demo_raw_sensor()
        with state._lock:
            state.raw_sensor = raw_snap
        current_gps = {
            "lat": s["lat"], "lon": s["lon"], "alt": s["alt"],
            "airspeed_kts": 260.0, "airspeed_ms": 133.0,
            "pitch_deg": 0.5, "roll_deg": 0.0, "yaw_deg": s["hdg"],
            "baro_alt": s["alt"], "vspeed_ms": 0.0,
            "timestamp": time.time(),
        }
        current_raw = raw_snap
        try:
            state.GPS_QUEUE.put(current_gps, block=False)
        except Exception:
            pass

    # ── IRS DEAD-RECKONING STUB ───────────────────────────────────────────────
    _publish_component_inputs(current_gps, current_raw)
    _call_function_components(current_gps, current_raw)

    if IRS_INPUT == "demo":
        if DATA_SOURCE == "csv" and _csv["loaded"]:
            try:
                state.IRS_QUEUE.put({
                    "lat": current_gps["irs_lat"],
                    "lon": current_gps["irs_lon"],
                    "alt": current_gps["irs_alt"],
                    "error_m": current_gps.get("irs_error_m"),
                    "pitch_deg": current_gps.get("irs_pitch_deg"),
                    "roll_deg": current_gps.get("irs_roll_deg"),
                    "yaw_deg": current_gps.get("irs_yaw_deg"),
                    "groundspeed_ms": current_gps.get("irs_groundspeed_ms"),
                    "vertical_speed_ms": current_gps.get("irs_vertical_speed_ms"),
                    "timestamp": time.time(),
                }, block=False)
            except Exception:
                pass
        else:
            # In accelerated playback, the loop ticks faster instead of making
            # each simulated tick larger.
            drift_scale = 1
            s["irs_lat_off"] += (drift_scale * _IRS_DRIFT_RATE_M_PER_TICK
                                 * math.cos(_IRS_DRIFT_HEADING_RAD) / 111_320.0)
            s["irs_lon_off"] += (drift_scale * _IRS_DRIFT_RATE_M_PER_TICK
                                 * math.sin(_IRS_DRIFT_HEADING_RAD)
                                 / (111_320.0 * math.cos(math.radians(s["lat"]))))
            irs_lat = s["lat"] + s["irs_lat_off"] + randn() * 3 / 111_320.0
            irs_lon = s["lon"] + s["irs_lon_off"] + randn() * 3 / (
                111_320.0 * math.cos(math.radians(s["lat"])))
            try:
                state.IRS_QUEUE.put({
                    "lat": irs_lat, "lon": irs_lon, "alt": s["alt"],
                    "error_m": haversine_m(s["lat"], s["lon"], irs_lat, irs_lon),
                    "timestamp": time.time(),
                }, block=False)
            except Exception:
                pass

    # ── EKF ESTIMATE STUB ─────────────────────────────────────────────────────
    if EKF_INPUT == "demo":
        ekf_noise_m = 12 + 8 * math.sin(s["tick"] * 0.015)
        ekf_lat = s["lat"] + randn() * ekf_noise_m * 0.5 / 111_320.0
        ekf_lon = s["lon"] + randn() * ekf_noise_m * 0.5 / (
            111_320.0 * math.cos(math.radians(s["lat"])))

        scen  = s["scenario"]
        phase = s["tick"] - (s["spoof_start_tick"] or s["tick"])
        if scen == "clean":
            mahal = abs(randn()) * 0.5 + 0.2
        elif scen == "drift":
            mahal = max(0.1, min(1000.0, phase * 1.2) / 30.0 + abs(randn()) * 0.3)
        elif scen == "jump":
            mahal = (14.0 + abs(randn()) * 1.0) if phase > 0 else abs(randn()) * 0.4
        elif scen == "multi":
            mahal = min(18.0, phase * 0.8) + abs(randn()) * 0.5
        elif scen == "spoofed":
            mahal = (8.0 + abs(randn()) * 1.0) if phase > 0 else abs(randn()) * 0.4
        else:
            mahal = abs(randn()) * 0.4

        try:
            state.EKF_QUEUE.put({
                "lat": ekf_lat, "lon": ekf_lon, "alt": s["alt"],
                "mahal": round(mahal, 4),
                "detected": mahal > MAHAL_THRESHOLD,
                "timestamp": time.time(),
            }, block=False)
        except Exception:
            pass

    # ── SPOOFED GPS STUB ──────────────────────────────────────────────────────
    if SPOOF_INPUT == "demo":
        if DATA_SOURCE == "csv" and _csv["loaded"]:
            try:
                state.SPOOF_QUEUE.put({
                    "lat": current_gps["lat"], "lon": current_gps["lon"],
                    "alt": current_gps["alt"],
                    "active": current_gps.get("spoofing_active", False),
                    "spoofing_type": current_gps.get("spoofing_type", "NONE"),
                    "timestamp": time.time(),
                }, block=False)
            except Exception:
                pass
            return

        scen  = s["scenario"]
        phase = s["tick"] - (s["spoof_start_tick"] or s["tick"])
        if scen == "clean":
            s["gps_lat_off"] = 0.0
            s["gps_lon_off"] = 0.0
        elif scen == "drift":
            drift_m = phase * 1.2
            s["gps_lat_off"] = drift_m * 0.7 / 111_320.0
            s["gps_lon_off"] = drift_m * 0.7 / (
                111_320.0 * math.cos(math.radians(s["lat"])))
        elif scen == "jump":
            if s["spoof_start_tick"] is not None and s["tick"] > s["spoof_start_tick"]:
                s["gps_lat_off"] = 500.0 / 111_320.0
                s["gps_lon_off"] = 300.0 / (
                    111_320.0 * math.cos(math.radians(s["lat"])))
        elif scen == "multi":
            mx = min(800.0, phase * 2.5)
            my = min(600.0, phase * 1.8)
            s["gps_lat_off"] = mx / 111_320.0
            s["gps_lon_off"] = my / (111_320.0 * math.cos(math.radians(s["lat"])))

        spoof_lat = s["lat"] + s["gps_lat_off"] + randn() * 8 / 111_320.0
        spoof_lon = s["lon"] + s["gps_lon_off"] + randn() * 8 / (
            111_320.0 * math.cos(math.radians(s["lat"])))
        try:
            state.SPOOF_QUEUE.put({
                "lat": spoof_lat, "lon": spoof_lon, "alt": s["alt"],
                "timestamp": time.time(),
            }, block=False)
        except Exception:
            pass


def init_simulator() -> None:
    """
    Called once at startup from app.py before the ingestion loop starts.
    Loads the CSV if DATA_SOURCE = "csv"; falls back to demo on failure.
    """
    if DATA_SOURCE == "csv":
        success = _load_csv()
        if not success:
            print("[simulator] Falling back to synthetic demo flight path.")
            import config as _cfg
            _cfg.DATA_SOURCE = "demo"
