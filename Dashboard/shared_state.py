"""
Shared runtime state for queues, tracks, KPI values, and raw sensor snapshots.
"""

import queue
import threading

from config import DEFAULT_SPEED_MULT, MAX_RESIDUAL_POINTS, MAX_LOG_ENTRIES

# ── INTER-COMPONENT QUEUES ────────────────────────────────────────────────────
GPS_QUEUE   = queue.Queue(maxsize=200)
SPOOF_QUEUE = queue.Queue(maxsize=200)
EKF_QUEUE   = queue.Queue(maxsize=200)
IRS_QUEUE   = queue.Queue(maxsize=200)

# Dedicated input queues for real modules. The simulator publishes the latest
# normalised row here without competing with ingestion.py's dashboard queues.
EKF_INPUT_QUEUE   = queue.Queue(maxsize=200)
IRS_INPUT_QUEUE   = queue.Queue(maxsize=200)
SPOOF_INPUT_QUEUE = queue.Queue(maxsize=200)

# ── THREAD LOCK ───────────────────────────────────────────────────────────────
_lock = threading.Lock()

# ── SPEED MULTIPLIER ──────────────────────────────────────────────────────────
# Written by the UI speed-slider callback; read by the ingestion loop.
# Protected by _lock for writes; reads are atomic enough for int.
speed_mult = 1   # 1 = real-time, 2 = 2x, ... 30 = 30x
paused = False

# ── MAP TRACK RING BUFFERS ────────────────────────────────────────────────────
truth_track = []
ekf_track   = []
surrogate_track = []
spoof_track = []
gps_track   = []
irs_track   = []

# ── INNOVATION RESIDUAL RING BUFFER ───────────────────────────────────────────
residual_times  = []
residual_values = []

# ── EVENT LOG ─────────────────────────────────────────────────────────────────
event_log = []

# ── RAW SENSOR SNAPSHOT ───────────────────────────────────────────────────────
# Updated every pipeline tick with the full CSV row dict.
# Read (under lock) by the Raw Sensor tab callback.
raw_sensor = {}

# ── KPI SNAPSHOT ──────────────────────────────────────────────────────────────
kpi = {
    "ekf_error_m":    0.0,
    "irs_error_m":    0.0,
    "gps_error_m":    0.0,
    "mahal":          0.0,
    "detected":       False,
    "detections":     0,
    "false_positives": 0,
    "scenario":       "CLEAN",
    "gps_status":     "NOMINAL",
    "paused":         False,
    "elapsed_s":      0.0,
    "row_index":      0,        # current CSV row being processed
    "total_rows":     0,        # total rows in loaded CSV (0 if demo)
}

# ── CSV LOGGER HANDLES ────────────────────────────────────────────────────────
_csv_writer = None
_csv_file   = None


def _clear_queue(q: queue.Queue) -> None:
    while not q.empty():
        try:
            q.get_nowait()
        except Exception:
            break


def reset_runtime_state() -> None:
    """Reset all live dashboard state for a fresh server process."""
    global speed_mult, paused, raw_sensor, _csv_writer, _csv_file

    with _lock:
        for q in (
            GPS_QUEUE, SPOOF_QUEUE, EKF_QUEUE, IRS_QUEUE,
            EKF_INPUT_QUEUE, IRS_INPUT_QUEUE, SPOOF_INPUT_QUEUE,
        ):
            _clear_queue(q)

        truth_track.clear()
        ekf_track.clear()
        surrogate_track.clear()
        spoof_track.clear()
        gps_track.clear()
        irs_track.clear()
        residual_times.clear()
        residual_values.clear()
        event_log.clear()

        speed_mult = DEFAULT_SPEED_MULT
        paused = False
        raw_sensor = {}
        kpi.clear()
        kpi.update({
            "ekf_error_m":    0.0,
            "irs_error_m":    0.0,
            "gps_error_m":    0.0,
            "mahal":          0.0,
            "detected":       False,
            "detections":     0,
            "false_positives": 0,
            "scenario":       "CLEAN",
            "gps_status":     "NOMINAL",
            "paused":         False,
            "elapsed_s":      0.0,
            "row_index":      0,
            "total_rows":     0,
        })

        if _csv_file:
            try:
                _csv_file.close()
            except Exception:
                pass
        _csv_writer = None
        _csv_file = None
