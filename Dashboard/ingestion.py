"""
Background ingestion loop for dashboard playback.
"""

import csv
import os
import time
from datetime import datetime

from config import MAHAL_THRESHOLD, RESULTS_DIR, DATA_SOURCE, PLAYBACK_HZ
import shared_state as state
from simulator import simulator_tick, _demo_state
from utils import haversine_m, distance_3d_m, push_track, push_residual, add_event


def _open_csv_logger() -> None:
    """Open a new timestamped results CSV for this session."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fname = os.path.join(
        RESULTS_DIR,
        f"scenario_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )
    f      = open(fname, "w", newline="")
    writer = csv.writer(f)
    writer.writerow([
        "elapsed_s", "row_index",
        "truth_lat", "truth_lon",
        "ekf_lat",   "ekf_lon",   "ekf_error_m",
        "surrogate_lat", "surrogate_lon", "surrogate_error_m",
        "irs_lat",   "irs_lon",   "irs_error_m",
        "spoof_lat", "spoof_lon", "spoof_error_m",
        "mahal_d",   "detected",  "scenario", "speed_mult",
    ])
    state._csv_writer = writer
    state._csv_file   = f
    print(f"[ingestion] Results CSV -> {fname}")


def _drain(q):
    """Drain a queue and return the most recent item (None if empty)."""
    item = None
    while not q.empty():
        try:
            item = q.get_nowait()
        except Exception:
            break
    return item


def _data_ingestion_loop() -> None:
    """
    Main ingestion loop — runs as a daemon thread.

    Pipeline per tick:
      simulator_tick() → one CSV row processed → queues populated
      → drain queues → compute errors → update shared state → sleep
    """
    t0         = time.time()
    csv_opened = False
    last_flush = t0

    while True:
        loop_start = time.time()
        elapsed    = loop_start - t0
        speed_mult = max(1, int(getattr(state, "speed_mult", 1)))
        target_interval = 1.0 / (max(1, PLAYBACK_HZ) * speed_mult)

        with state._lock:
            paused = state.paused
            state.kpi["paused"] = paused

        if paused:
            time.sleep(target_interval)
            continue

        # ── 1. ADVANCE PIPELINE ───────────────────────────────────────────────
        # and pushes GPS, EKF, IRS, SPOOF items into their queues.
        # speed_mult shortens the sleep interval; rows are not skipped.
        simulator_tick()

        # ── 2. DRAIN QUEUES ───────────────────────────────────────────────────
        gps_item   = _drain(state.GPS_QUEUE)
        ekf_item   = _drain(state.EKF_QUEUE)
        irs_item   = _drain(state.IRS_QUEUE)
        spoof_item = _drain(state.SPOOF_QUEUE)

        # ── 3. UNPACK POSITIONS ───────────────────────────────────────────────
        truth_lat = truth_lon = truth_alt = None
        ekf_lat = ekf_lon = ekf_err = None
        surrogate_lat = surrogate_lon = surrogate_err = None
        irs_lat = irs_lon = irs_err = None
        spoof_lat = spoof_lon = spoof_alt = spoof_err = None
        mahal    = None
        detected = False

        gps_spoofing_active = False

        if gps_item:
            truth_lat = gps_item.get("truth_lat", gps_item["lat"])
            truth_lon = gps_item.get("truth_lon", gps_item["lon"])
            truth_alt = gps_item.get("truth_alt", gps_item.get("alt"))
            gps_spoofing_active = bool(gps_item.get("spoofing_active", False))
            has_observed_gps_truth = "truth_lat" in gps_item and "truth_lon" in gps_item
            if has_observed_gps_truth:
                spoof_lat = gps_item["lat"]
                spoof_lon = gps_item["lon"]
                spoof_alt = gps_item.get("alt")
                if truth_alt is not None and spoof_alt is not None:
                    spoof_err = distance_3d_m(
                        truth_lat, truth_lon, truth_alt,
                        spoof_lat, spoof_lon, spoof_alt,
                    )
                else:
                    spoof_err = haversine_m(truth_lat, truth_lon, spoof_lat, spoof_lon)

        if ekf_item:
            ekf_lat  = ekf_item["lat"]
            ekf_lon  = ekf_item["lon"]
            mahal    = ekf_item.get("mahal", 0.0)
            detected = ekf_item.get("detected", False)
            if truth_lat is not None:
                ekf_err = haversine_m(truth_lat, truth_lon, ekf_lat, ekf_lon)
            surrogate_lat = ekf_item.get("surrogate_lat")
            surrogate_lon = ekf_item.get("surrogate_lon")
            if surrogate_lat is not None and surrogate_lon is not None and truth_lat is not None:
                surrogate_err = haversine_m(truth_lat, truth_lon, surrogate_lat, surrogate_lon)

        if irs_item:
            irs_lat = irs_item["lat"]
            irs_lon = irs_item["lon"]
            irs_err = irs_item.get("error_m")
            if irs_err is None and truth_lat is not None:
                irs_err = haversine_m(truth_lat, truth_lon, irs_lat, irs_lon)

        if spoof_item:
            spoof_lat = spoof_item["lat"]
            spoof_lon = spoof_item["lon"]
            spoof_alt = spoof_item.get("alt", spoof_alt)
            gps_spoofing_active = gps_spoofing_active or bool(
                spoof_item.get("active", True)
            )
            if truth_lat is not None and spoof_err is None:
                if truth_alt is not None and spoof_alt is not None:
                    spoof_err = distance_3d_m(
                        truth_lat, truth_lon, truth_alt,
                        spoof_lat, spoof_lon, spoof_alt,
                    )
                else:
                    spoof_err = haversine_m(truth_lat, truth_lon, spoof_lat, spoof_lon)

        # ── 4. SPOOFING DETECTION EVENTS ──────────────────────────────────────
        s = _demo_state
        spoofing_active = bool(
            (gps_item or {}).get("spoofing_active", False)
            or (spoof_item or {}).get("active", False)
            or s["scenario"] != "clean"
        )

        if spoofing_active and not s.get("spoof_active_logged", False):
            s["spoof_active_logged"] = True
            attack_label = (gps_item or {}).get("spoofing_type") or s["scenario"].upper()
            add_event("warn", f"Spoofing simulation active - {attack_label}", elapsed)

        if detected and not s["spoofing_flagged"] and spoofing_active:
            s["spoofing_flagged"] = True
            s["detection_tick"]   = s["tick"]
            s["detections"]      += 1
            latency = ((s["tick"] - (s["spoof_start_tick"] or s["tick"]))
                       / max(1, PLAYBACK_HZ))
            add_event(
                "alert",
                (f"🚨 SPOOFING DETECTED — d={mahal:.3f} > {MAHAL_THRESHOLD}σ "
                 f"| latency {latency:.1f}s | {s['scenario'].upper()}"),
                elapsed,
            )

        if detected and not spoofing_active:
            s["false_positives"] += 1
            add_event("warn", f"⚡ FALSE POSITIVE — d={mahal:.3f}", elapsed)

        # ── 5. RING BUFFERS + KPI (under lock) ────────────────────────────────
        with state._lock:
            if truth_lat is not None:
                push_track(state.truth_track, (truth_lat, truth_lon))
            if ekf_lat is not None:
                push_track(state.ekf_track, (ekf_lat, ekf_lon))
            if surrogate_lat is not None and surrogate_lon is not None:
                push_track(state.surrogate_track, (surrogate_lat, surrogate_lon))
            if irs_lat is not None:
                push_track(state.irs_track, (irs_lat, irs_lon))
            if spoof_lat is not None:
                push_track(state.spoof_track, (spoof_lat, spoof_lon))
            if mahal is not None:
                push_residual(elapsed, mahal)

            state.kpi.update({
                "elapsed_s":      elapsed,
                "ekf_error_m":    round(ekf_err,   1) if ekf_err   is not None else 0.0,
                "irs_error_m":    round(irs_err,   1) if irs_err   is not None else 0.0,
                "gps_error_m":    round(spoof_err, 1) if spoof_err is not None else 0.0,
                "mahal":          round(mahal,      3) if mahal     is not None else 0.0,
                "detected":       detected,
                "detections":     s["detections"],
                "false_positives": s["false_positives"],
                "scenario":       s["scenario"].upper(),
                "gps_status": (
                    "SPOOFED" if (spoofing_active and detected) else
                    "SUSPECT" if spoofing_active else
                    "NOMINAL"
                ),
                "paused":         False,
            })

        # ── 6. CSV LOGGING ────────────────────────────────────────────────────
        if not csv_opened:
            _open_csv_logger()
            csv_opened = True

        if state._csv_writer and truth_lat is not None:
            state._csv_writer.writerow([
                round(elapsed, 2), state.kpi.get("row_index", 0),
                truth_lat, truth_lon,
                ekf_lat   or "", ekf_lon   or "", ekf_err   or "",
                surrogate_lat or "", surrogate_lon or "", surrogate_err or "",
                irs_lat   or "", irs_lon   or "", irs_err   or "",
                spoof_lat or "", spoof_lon or "", spoof_err or "",
                mahal or "", detected, s["scenario"], state.speed_mult,
            ])
            if time.time() - last_flush >= 1.0:
                state._csv_file.flush()
                last_flush = time.time()

        # ── 7. SLEEP for remainder of interval ────────────────────────────────
        elapsed_loop = time.time() - loop_start
        time.sleep(max(0.0, target_interval - elapsed_loop))
