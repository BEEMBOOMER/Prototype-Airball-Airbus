"""
Utility helpers shared across the dashboard modules.
"""

import math
import random

from config import MAX_RESIDUAL_POINTS, MAX_LOG_ENTRIES, MAX_TRACK_POINTS
import shared_state as state


# ── GEODESY ───────────────────────────────────────────────────────────────────

def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Return the great-circle distance in metres between two WGS-84 lat/lon points.

    Uses the Haversine formula, which is accurate to within ~0.3% for distances
    under a few thousand kilometres, which is more than sufficient for the
    dashboard's sub-kilometre position errors.
    """
    R = 6_371_000.0  # mean Earth radius in metres
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi    = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


def distance_3d_m(
    lat1: float, lon1: float, alt1_m: float,
    lat2: float, lon2: float, alt2_m: float,
) -> float:
    """Return straight-line metres using horizontal WGS-84 distance plus altitude."""
    horizontal_m = haversine_m(lat1, lon1, lat2, lon2)
    vertical_m = alt2_m - alt1_m
    return math.hypot(horizontal_m, vertical_m)


def move_coord(lat: float, lon: float, north_m: float, east_m: float):
    """
    Translate a WGS-84 lat/lon point by (north_m, east_m) metres.

    Uses a flat-Earth approximation valid within ~50 km of the origin.
    At Brisbane's latitude the longitude scaling factor is cos(-27.47°) ≈ 0.889,
    so east/west metres must be divided by that factor to get correct degrees.

    Returns:
        (new_lat, new_lon) as floats in decimal degrees.
    """
    new_lat = lat + (north_m / 111_320.0)
    new_lon = lon + (east_m  / (111_320.0 * math.cos(math.radians(lat))))
    return new_lat, new_lon


# ── RANDOM NUMBER HELPER ──────────────────────────────────────────────────────

def randn() -> float:
    """
    Return a single standard-normal (mean=0, std=1) sample via Box-Muller.

    We avoid numpy for this small call to keep it dependency-light and
    callable without the GIL releasing overhead in tight loops.
    """
    u = random.random() or 1e-10   # guard against log(0)
    v = random.random() or 1e-10
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


# ── TIME FORMATTING ───────────────────────────────────────────────────────────

def elapsed_str(secs: float) -> str:
    """Format a number of elapsed seconds as a 'MM:SS' string for the event log."""
    m, s = divmod(int(secs), 60)
    return f"{m:02d}:{s:02d}"


# ── RING-BUFFER HELPERS ───────────────────────────────────────────────────────
# These functions write to shared_state ring buffers under the shared lock.
# They are the ONLY sanctioned way to append to those lists.

def add_event(level: str, msg: str, t: float) -> None:
    """
    Prepend a timestamped entry to the event log.

    Args:
        level: "alert" | "warn" | "ok" | "info"
        msg:   Human-readable description of the event.
        t:     Elapsed seconds since session start (used as the timestamp label).

    The log is capped at MAX_LOG_ENTRIES to prevent unbounded growth.
    Newest entry is at index 0 so the dashboard panel shows latest-first.
    """
    with state._lock:
        state.event_log.insert(0, {
            "time":  elapsed_str(t),
            "level": level,
            "msg":   msg,
        })
        if len(state.event_log) > MAX_LOG_ENTRIES:
            state.event_log.pop()


def push_track(arr: list, point: tuple) -> None:
    """
    Append a (lat, lon) point to a track history.

    The caller is responsible for holding state._lock if needed.
    Track histories stay bounded for responsive rendering, but the first point
    is retained so the displayed route remains anchored at its origin.
    """
    if arr and arr[-1] == point:
        return
    arr.append(point)
    if len(arr) > MAX_TRACK_POINTS:
        # Keep the route origin pinned so the plotted path grows from a stable
        # start while still bounding memory and browser payload.
        arr.pop(1)


def push_residual(t: float, d: float) -> None:
    """
    Append a Mahalanobis distance sample to the innovation residual ring buffer.

    Args:
        t: elapsed seconds (converted to "MM:SS" label for the x-axis).
        d: Mahalanobis distance value at this timestep.

    The caller is responsible for holding state._lock if needed.
    """
    state.residual_times.append(elapsed_str(t))
    state.residual_values.append(round(d, 4))
    if len(state.residual_times) > MAX_RESIDUAL_POINTS:
        state.residual_times.pop(0)
        state.residual_values.pop(0)
