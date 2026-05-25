"""
Central dashboard configuration.

This file controls the playback source, column mappings, pipeline modes, and
local Dash server settings.
"""

# ── DATA SOURCE ───────────────────────────────────────────────────────────────
# START HERE FOR INPUT DATA
# 1. Set DATA_SOURCE, CSV_PATH, and PLAYBACK_HZ.
# 2. For a different processed CSV with the same schema, only change CSV_PATH.
# 3. If column names differ, edit the CCOL_* mappings below.
# 4. If units differ, update _normalise_custom() in simulator.py.
#
# "csv"   → play back a CSV file one row at a time per pipeline cycle
# "demo"  → synthetic Brisbane flight (no CSV required)
DATA_SOURCE = "csv"  # uses bundled QF11 clean CSV by default

from pathlib import Path

# Default processed flight data file. This drives:
#   - ground truth from latitude/longitude/altitude_m
#   - observed GPS from truth, or truth + spoof offsets while spoofing_active
#   - IRS track from irs_latitude/irs_longitude/irs_altitude_m
#   - raw sensor tab values
#
# To test another CSV with the same schema, replace only this path. Absolute
# paths also work, e.g. CSV_PATH = r"C:\path\to\file.csv".
import os

# Default bundled flight data. Override without editing this file:
#   PowerShell: $env:AIRBALL_CSV_PATH = r"C:\path\to\your.csv"
#   CMD:        set AIRBALL_CSV_PATH=C:\path\to\your.csv
CSV_PATH = os.environ.get(
    "AIRBALL_CSV_PATH",
    str(
        Path(__file__).resolve().parent.parent
        / "variant2_real_irs_full_rows_for_anay"
        / "JL771-SYD-NRT-B747-variant2-heading-real-irs-full-dashboard.csv"
    ),
)

# Legacy alias kept for backward compat
JSBSIM_CSV_PATH = CSV_PATH

# Base playback rate (rows consumed per pipeline cycle at speed ×1).
# At 10 Hz, one row is processed every 100 ms of sim time.
# The user can multiply this via the Speed Multiplier slider in the UI.
PLAYBACK_HZ = 10                        # ← match to your CSV output rate

# Legacy alias
JSBSIM_PLAYBACK_HZ = PLAYBACK_HZ

# ── CUSTOM CSV COLUMN NAMES ───────────────────────────────────────────────────
# Column names for the processed/custom sensor CSV.
# If a new CSV uses the same names, leave these alone. If a new CSV uses
# different headers, remap the relevant CCOL_* values here rather than editing
# the rest of the dashboard.
#
# RELEVANT columns selected from the full set:
#   latitude, longitude, altitude_m  → position (primary)
#   baro_altitude_m                  → barometric alt (EKF observation)
#   true_airspeed_ms, ground_speed_ms → speed inputs to surrogate model
#   vertical_speed_ms                → climb/descent rate
#   heading_deg                      → yaw / track direction
#   pitch_deg, roll_deg, yaw_rate_degs → attitude (surrogate model inputs)
#   throttle_pct, elevator_deg, aileron_deg, rudder_deg → control inputs
#   mach, load_factor_nz             → aerodynamic state
#
# EXCLUDED (not used in surrogate model or EKF):
#   angle_of_attack_deg, sideslip_deg  → useful for advanced model, omitted here
#   air_density_kgm3                   → constant assumption at cruise
#   n1_engine0_pct, thrust_lbs_total   → redundant with throttle_pct
#   on_ground                          → filter stops when True; noted in raw tab
#   squawk, data_source                → metadata, shown in raw tab only

# Custom sensor CSV column names
CCOL_LAT        = "latitude"
CCOL_LON        = "longitude"
CCOL_ALT_M      = "altitude_m"
CCOL_BARO_ALT   = "baro_altitude_m"
CCOL_GND_SPD    = "ground_speed_ms"
CCOL_TAS        = "true_airspeed_ms"
CCOL_VSPD       = "vertical_speed_ms"
CCOL_HDG        = "heading_deg"
CCOL_PITCH      = "pitch_deg"
CCOL_ROLL       = "roll_deg"
CCOL_YAW_RATE   = "yaw_rate_degs"
CCOL_THROTTLE   = "throttle_pct"
CCOL_ELEVATOR   = "elevator_deg"
CCOL_AILERON    = "aileron_deg"
CCOL_RUDDER     = "rudder_deg"
CCOL_MACH       = "mach"
CCOL_LOAD_FACTOR = "load_factor_nz"

# Spoofing columns:
#   spoofing_active false -> GPS uses latitude/longitude.
#   spoofing_active true  -> GPS uses latitude/longitude plus spoof offsets.
CCOL_SPOOF_ACTIVE = "spoofing_active"
CCOL_SPOOF_TYPE = "spoofing_type"
CCOL_SPOOF_LAT_OFFSET = "spoof_lat_offset_deg"
CCOL_SPOOF_LON_OFFSET = "spoof_lon_offset_deg"
CCOL_SPOOF_ALT_OFFSET = "spoof_alt_offset_m"
CCOL_SPOOF_SPD_OFFSET = "spoof_spd_offset_ms"
CCOL_SPOOF_HDG_OFFSET = "spoof_hdg_offset_deg"

# IRS columns used for the live IRS track during CSV playback.
# Leave IRS_INPUT = "demo" for normal processed-CSV testing; simulator.py will
# publish these CSV values instead of synthetic IRS drift.
CCOL_IRS_LAT = "irs_latitude"
CCOL_IRS_LON = "irs_longitude"
CCOL_IRS_ALT_M = "irs_altitude_m"
CCOL_IRS_POS_ERROR_M = "irs_pos_error_m"
CCOL_IRS_PITCH = "irs_pitch_deg"
CCOL_IRS_ROLL = "irs_roll_deg"
CCOL_IRS_TRUE_HEADING = "irs_true_heading_deg"
CCOL_IRS_GROUNDSPEED = "irs_groundspeed_ms"
CCOL_IRS_VERTICAL_SPEED = "irs_vertical_speed_ms"

# All custom columns (used for auto-detection)
CUSTOM_COLS = [CCOL_LAT, CCOL_LON, CCOL_ALT_M]  # minimum required set

# ── JSBSim column names (fallback if custom columns not found) ────────────────
COL_TIME       = "time"
COL_LAT        = "position/lat-geod-deg"
COL_LON        = "position/long-gc-deg"
COL_ALT_FT     = "position/h-sl-ft"
COL_AIRSPEED   = "velocities/vc-kts"
COL_PITCH      = "attitude/pitch-rad"
COL_ROLL       = "attitude/roll-rad"
COL_HEADING    = "attitude/heading-true-rad"
COL_VSPEED_FPS = "velocities/vd-fps"

# ── PIPELINE INPUTS ───────────────────────────────────────────────────────────
# "demo"  → dashboard synthesises track internally
# "queue" → external module pushes dicts into the respective queue
# In CSV mode, IRS_INPUT = "demo" and SPOOF_INPUT = "demo" use the processed
# CSV's irs_* and spoof_* columns. The synthetic demo stubs are only used when
# DATA_SOURCE = "demo".
# "function" -> dashboard calls your configured function once per CSV tick
#
# EKF_INPUT controls the cyan EKF/surrogate estimate and Mahalanobis residual.
# IRS_INPUT controls the grey IRS fallback track.
# SPOOF_INPUT controls the red spoofed-GPS track.
EKF_INPUT   = "function"
IRS_INPUT   = "demo"
SPOOF_INPUT = "demo"

# Extra input mode:
#   "function" -> call the configured module/file function once per pipeline tick.
# Keep "demo" for built-in stubs, or use "queue" when another process/thread
# pushes dicts into shared_state.EKF_QUEUE / IRS_QUEUE / SPOOF_QUEUE itself.
#
# Use either:
#   "module_name:function_name"          e.g. "ekf_runner:update"
#   "relative/path/to/file.py:function"  e.g. "modules/ekf.py:step"
#
# Each function is called once per tick with the latest row. Supported signatures:
#   fn(gps_row, raw_row, state)
#   fn(gps_row, raw_row)
#   fn(gps_row)
#   fn()
#
# Return a dict to publish it to that component's output queue, or return None if
# the function pushes to shared_state itself. Expected return dicts:
#   EKF:   {"lat", "lon", optional "alt", "mahal", "detected", "timestamp"}
#   IRS:   {"lat", "lon", optional "alt", "error_m", "timestamp"}
#   SPOOF: {"lat", "lon", optional "alt", "timestamp"}
EKF_FUNCTION   = "../EKF_Filter/ekf/dashboard_adapter.py:update"
IRS_FUNCTION   = ""
SPOOF_FUNCTION = ""

# ── EKF DETECTION THRESHOLD ───────────────────────────────────────────────────
MAHAL_THRESHOLD = 3.0   # 3-sigma → ~0.3% FPR under Gaussian noise

# ── DASHBOARD SERVER ──────────────────────────────────────────────────────────
# Loopback-only: this keeps the Dash app accessible from this computer only.
DASH_HOST  = "127.0.0.1"
DASH_PORT  = 8050
DASH_DEBUG = False      # keep False — avoids Python 3.12+ pkgutil issue

# Dashboard poll interval in ms (2 Hz = 500 ms). The ingestion pipeline runs
# separately at PLAYBACK_HZ * speed_mult so high-speed playback can process
# rows faster without forcing the browser to redraw every row.
UPDATE_INTERVAL_MS = 500

# ── SPEED MULTIPLIER ──────────────────────────────────────────────────────────
# Default playback speed multiplier (1 = real-time, 30 = 30x faster).
# Changed at runtime via the Speed slider in the UI (stored in shared_state).
# The multiplier increases processing rate; CSV rows are not skipped.
DEFAULT_SPEED_MULT = 1

# ── RESULTS OUTPUT ────────────────────────────────────────────────────────────
RESULTS_DIR = "results"

# ── RING-BUFFER SIZES ─────────────────────────────────────────────────────────
MAX_TRACK_POINTS    = 600
MAX_RENDER_TRACK_POINTS = 900
MAX_RESIDUAL_POINTS = 300
MAX_LOG_ENTRIES     = 50
