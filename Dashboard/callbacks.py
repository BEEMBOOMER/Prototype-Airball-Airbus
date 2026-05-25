"""
Dash callback registration and UI update logic.
"""

from datetime import datetime

import dash
from dash import Input, Output, State, html
import plotly.graph_objects as go

from config import (
    MAHAL_THRESHOLD, MAX_RENDER_TRACK_POINTS, MAX_RESIDUAL_POINTS, PLAYBACK_HZ,
)
import shared_state as state
from simulator import _demo_state
from layout import (
    _make_empty_map, _make_empty_residual,
    C_EKF, C_SPOOF, C_IRS, C_TRUTH, C_SURROGATE,
    C_WARN, C_ALERT, C_TEXT, C_MUTED, C_SURF, C_GRID,
)
from utils import add_event, elapsed_str

# ── RAW SENSOR FIELD DEFINITIONS ─────────────────────────────────────────────
# (field_key, display_label, unit_suffix)
# Kept: navigation-critical and surrogate-model inputs.
# Dropped from display (still logged to CSV if present):
#   angle_of_attack_deg, sideslip_deg  → useful for advanced model; shown if present
#   air_density_kgm3                   → near-constant at cruise; shown if present
#   n1_engine0_pct, thrust_lbs_total   → redundant with throttle_pct; shown if present
#   on_ground, squawk, data_source     → metadata; shown in extras section
RAW_FIELDS_PRIMARY = [
    ("latitude",          "Latitude",          "°"),
    ("longitude",         "Longitude",         "°"),
    ("altitude_m",        "Altitude",          "m"),
    ("baro_altitude_m",   "Baro Altitude",     "m"),
    ("true_airspeed_ms",  "True Airspeed",     "m/s"),
    ("ground_speed_ms",   "Ground Speed",      "m/s"),
    ("vertical_speed_ms", "Vertical Speed",    "m/s"),
    ("heading_deg",       "Heading",           "°"),
    ("pitch_deg",         "Pitch",             "°"),
    ("roll_deg",          "Roll",              "°"),
    ("yaw_rate_degs",     "Yaw Rate",          "°/s"),
    ("throttle_pct",      "Throttle",          "%"),
    ("elevator_deg",      "Elevator",          "°"),
    ("aileron_deg",       "Aileron",           "°"),
    ("rudder_deg",        "Rudder",            "°"),
    ("mach",              "Mach",              ""),
    ("load_factor_nz",    "Load Factor",       "g"),
]
RAW_FIELDS_EXTRA = [
    ("gps_latitude",        "GPS Latitude",    "deg"),
    ("gps_longitude",       "GPS Longitude",   "deg"),
    ("gps_altitude_m",      "GPS Altitude",    "m"),
    ("true_latitude",       "True Latitude",   "deg"),
    ("true_longitude",      "True Longitude",  "deg"),
    ("true_altitude_m",     "True Altitude",   "m"),
    ("spoofed_latitude",    "Spoofed Latitude", "deg"),
    ("spoofed_longitude",   "Spoofed Longitude", "deg"),
    ("spoofed_altitude_m",  "Spoofed Altitude", "m"),
    ("spoofing_active",     "Spoofing Active", ""),
    ("spoofing_type",       "Spoofing Type",   ""),
    ("attack_type",         "Attack Type",     ""),
    ("gps_error_m",         "GPS Error",       "m"),
    ("irs_error_m",         "IRS Error",       "m"),
    ("surrogate_error_m",   "Surrogate Error", "m"),
    ("angle_of_attack_deg", "AoA",             "°"),
    ("sideslip_deg",        "Sideslip",        "°"),
    ("air_density_kgm3",    "Air Density",     "kg/m³"),
    ("n1_engine0_pct",      "N1 Engine 0",     "%"),
    ("thrust_lbs_total",    "Thrust Total",    "lbs"),
    ("on_ground",           "On Ground",       ""),
    ("squawk",              "Squawk",          ""),
    ("data_source",         "Data Source",     ""),
    ("spoofing_intensity",  "Spoof Intensity", ""),
    ("spoof_lat_offset_deg", "Spoof Lat Offset", "deg"),
    ("spoof_lon_offset_deg", "Spoof Lon Offset", "deg"),
    ("spoof_alt_offset_m",  "Spoof Alt Offset", "m"),
]


def _auto_label(field_name: str) -> str:
    """Convert raw CSV keys into readable labels for fallback rendering."""
    return str(field_name).replace("_", " ").strip().title()


def _make_sensor_cell(label: str, value, unit: str, highlight: bool = False) -> html.Div:
    """Build one sensor value cell for the Raw Sensor grid."""
    color = C_EKF if highlight else C_TEXT
    return html.Div(className="sensor-cell", children=[
        html.Div(label, className="sensor-cell-label"),
        html.Div(children=[
            html.Span(str(value), className="sensor-cell-value",
                      style={"color": color}),
            html.Span(f" {unit}" if unit else "", className="sensor-cell-unit"),
        ]),
    ])


def _largest_triangle_downsample(track, limit):
    """Linear-time visual downsampling that preserves bends better than skipping."""
    if len(track) <= limit or limit < 3:
        return track

    sampled = [track[0]]
    bucket_size = (len(track) - 2) / (limit - 2)
    anchor_idx = 0

    for i in range(limit - 2):
        bucket_start = int(1 + i * bucket_size)
        bucket_end = int(1 + (i + 1) * bucket_size)
        bucket = track[bucket_start:bucket_end] or [track[bucket_start]]

        next_start = int(1 + (i + 1) * bucket_size)
        next_end = int(1 + (i + 2) * bucket_size)
        next_bucket = track[next_start:next_end] or [track[-1]]
        avg_lat = sum(p[0] for p in next_bucket) / len(next_bucket)
        avg_lon = sum(p[1] for p in next_bucket) / len(next_bucket)

        anchor = track[anchor_idx]
        best_point = bucket[0]
        best_area = -1.0
        for point in bucket:
            area = abs(
                (anchor[1] - avg_lon) * (point[0] - anchor[0])
                - (anchor[1] - point[1]) * (avg_lat - anchor[0])
            )
            if area > best_area:
                best_area = area
                best_point = point

        sampled.append(best_point)
        anchor_idx = bucket_start + bucket.index(best_point)

    sampled.append(track[-1])
    return sampled


def _render_track_points(track):
    """Return a display-sized path while preserving route shape and curves."""
    return _largest_triangle_downsample(track, MAX_RENDER_TRACK_POINTS)


def register_callbacks(app: dash.Dash) -> None:
    """Register all Dash callbacks. Called once from app.py."""

    # ── 1. SCENARIO BUTTON HANDLER ────────────────────────────────────────────

    @app.callback(
        Output("current-scenario",      "data"),
        Output("active-scenario-label", "children"),
        [Input("btn-clean", "n_clicks"),
         Input("btn-drift", "n_clicks"),
         Input("btn-jump",  "n_clicks"),
         Input("btn-multi", "n_clicks")],
        prevent_initial_call=True,
    )
    def handle_scenario_buttons(n_clean, n_drift, n_jump, n_multi):
        ctx = dash.callback_context
        if not ctx.triggered:
            return dash.no_update, dash.no_update

        btn_id = ctx.triggered[0]["prop_id"].split(".")[0]
        scenario_map = {
            "btn-clean": ("clean", "▸ CLEAN CRUISE"),
            "btn-drift": ("drift", "▸ GRADUAL DRIFT — active"),
            "btn-jump":  ("jump",  "▸ STEP-JUMP — active"),
            "btn-multi": ("multi", "▸ MULTI-AXIS — active"),
        }
        scen_key, label = scenario_map.get(btn_id, ("clean", "▸ CLEAN CRUISE"))

        s = _demo_state
        s["scenario"]         = scen_key
        s["gps_lat_off"]      = 0.0
        s["gps_lon_off"]      = 0.0
        s["spoofing_flagged"] = False
        s["spoof_active_logged"] = False
        s["detection_tick"]   = None
        s["spoof_start_tick"] = None if scen_key == "clean" else s["tick"]

        add_event("info", f"▶ Scenario → {scen_key.upper()}", state.kpi["elapsed_s"])
        if scen_key != "clean":
            add_event("warn",
                      f"Attack armed. Monitoring d > {MAHAL_THRESHOLD}σ",
                      state.kpi["elapsed_s"])
        return scen_key, label

    # ── 2. SPEED SLIDER ───────────────────────────────────────────────────────

    @app.callback(
        Output("speed-label-display", "children"),
        Output("kpi-speed",           "children"),
        Input("speed-slider",         "value"),
        prevent_initial_call=False,
    )
    def handle_speed_slider(val):
        """Write speed_mult to shared_state so ingestion loop reads it next tick."""
        mult = int(val) if val else 1
        with state._lock:
            state.speed_mult = mult
        label = f"{mult}×"
        sub   = f"Speed: {mult}x ({mult * PLAYBACK_HZ} rows/s, no skipped rows)"
        return label, sub

    @app.callback(
        Output("btn-pause", "children"),
        Output("btn-pause", "className"),
        Input("btn-pause", "n_clicks"),
        prevent_initial_call=False,
    )
    def handle_pause_button(n_clicks):
        paused = bool(n_clicks and n_clicks % 2 == 1)
        with state._lock:
            state.paused = paused
            state.kpi["paused"] = paused
        return ("Resume", "pause-btn paused") if paused else ("Pause", "pause-btn")

    # ── 3. TAB SWITCHING ──────────────────────────────────────────────────────

    @app.callback(
        Output("tab-flight",     "style"),
        Output("tab-raw",        "style"),
        Output("tab-btn-flight", "className"),
        Output("tab-btn-raw",    "className"),
        Output("active-tab",     "data"),
        [Input("tab-btn-flight", "n_clicks"),
         Input("tab-btn-raw",    "n_clicks")],
        State("active-tab", "data"),
        prevent_initial_call=False,
    )
    def handle_tab_switch(n_flight, n_raw, current_tab):
        ctx = dash.callback_context

        # Determine which tab was clicked (default to flight)
        if ctx.triggered and ctx.triggered[0]["prop_id"] != ".":
            clicked = ctx.triggered[0]["prop_id"].split(".")[0]
            tab = "raw" if clicked == "tab-btn-raw" else "flight"
        else:
            tab = current_tab or "flight"

        flight_style = {
            "display": "grid", "gridTemplateColumns": "1fr 340px",
            "gap": "8px", "padding": "8px 12px",
            "height": "calc(100vh - 270px)", "minHeight": "400px",
        }
        raw_style = {
            "display": "block",
            "padding": "8px 12px",
            "height": "calc(100vh - 270px)", "overflowY": "auto",
        }
        hidden = {"display": "none"}

        if tab == "raw":
            return hidden, raw_style, "tab-btn", "tab-btn active", "raw"
        else:
            return flight_style, hidden, "tab-btn active", "tab-btn", "flight"

    # ── 4. MASTER DASHBOARD UPDATE (Flight Tracks tab) ────────────────────────

    @app.callback(
        Output("map-graph",        "figure"),
        Output("residual-chart",   "figure"),
        Output("residual-chart",   "extendData"),
        Output("event-log-panel",  "children"),
        Output("alert-banner",     "className"),
        Output("banner-text",      "children"),
        Output("banner-time",      "children"),
        Output("topbar-clock",     "children"),
        Output("hdr-gps",          "children"),
        Output("hdr-gps",          "style"),
        Output("hdr-ekf",          "children"),
        Output("hdr-irs",          "children"),
        Output("hdr-mahal",        "children"),
        Output("hdr-mahal",        "style"),
        Output("hdr-scen",         "children"),
        Output("kpi-ekf",          "children"),
        Output("kpi-ekf",          "className"),
        Output("kpi-irs",          "children"),
        Output("kpi-gps",          "children"),
        Output("kpi-gps",          "className"),
        Output("kpi-det",          "children"),
        Output("kpi-det",          "className"),
        Output("kpi-fp",           "children"),
        Output("kpi-progress",     "children"),
        Output("map-badge",        "children"),
        Output("map-badge",        "className"),
        Output("residual-badge",   "children"),
        Output("residual-badge",   "className"),
        Output("spoof-led",        "className"),
        Output("render-state",     "data"),
        Input("interval", "n_intervals"),
        State("render-state", "data"),
        State("active-tab", "data"),
    )
    def update_dashboard(_, render_state, active_tab):
        # ── Snapshot under lock ────────────────────────────────────────────────
        with state._lock:
            t_track  = list(state.truth_track)
            e_track  = list(state.ekf_track)
            s_track  = list(state.surrogate_track)
            g_track  = list(state.spoof_track)
            i_track  = list(state.irs_track)
            r_times  = list(state.residual_times)
            r_vals   = list(state.residual_values)
            ev_log   = list(state.event_log)
            snap_kpi = dict(state.kpi)

        # ── MAP ───────────────────────────────────────────────────────────────
        render_state = render_state or {}
        map_fig_update = dash.no_update
        prev_residual_len = int(render_state.get("residual_len", 0) or 0)
        reset_residual = (
            prev_residual_len > len(r_times)
            or (prev_residual_len >= MAX_RESIDUAL_POINTS and len(r_times) >= MAX_RESIDUAL_POINTS)
        )

        if active_tab == "flight":
            map_fig_update = _make_empty_map()
            for trace_idx, track in zip([0, 2, 4, 6, 8], [t_track, e_track, s_track, g_track, i_track]):
                shown = _render_track_points(track)
                map_fig_update.data[trace_idx].lat = [p[0] for p in shown]
                map_fig_update.data[trace_idx].lon = [p[1] for p in shown]
                if shown:
                    marker_points = [shown[0]] if len(shown) == 1 else [shown[0], shown[-1]]
                    map_fig_update.data[trace_idx + 1].lat = [p[0] for p in marker_points]
                    map_fig_update.data[trace_idx + 1].lon = [p[1] for p in marker_points]

            center_track = e_track or s_track or g_track or t_track or i_track
            if center_track:
                map_fig_update.update_layout(mapbox=dict(
                    style="open-street-map",
                    center=dict(lat=center_track[-1][0], lon=center_track[-1][1]),
                    zoom=8,
                ))

        # ── RESIDUAL CHART ────────────────────────────────────────────────────
        res_fig_update = dash.no_update
        res_extend = dash.no_update
        if False:
            res_fig.add_trace(go.Scatter(
                x=r_times, y=r_vals, mode="lines",
                fill="tozeroy", fillcolor="rgba(0,196,212,0.06)",
                line=dict(color=C_EKF, width=1.8), name="Mahalanobis d",
            ))
            res_fig.add_trace(go.Scatter(
                x=r_times, y=[MAHAL_THRESHOLD] * len(r_times), mode="lines",
                line=dict(color=C_ALERT, width=1.2, dash="dot"),
                name=f"3σ = {MAHAL_THRESHOLD}",
            ))
            anomaly_y = [v if v > MAHAL_THRESHOLD else None for v in r_vals]
            res_fig.add_trace(go.Scatter(
                x=r_times, y=anomaly_y, mode="lines",
                fill="tozeroy", fillcolor="rgba(255,59,92,0.10)",
                line=dict(color="rgba(255,59,92,0.5)", width=0),
                name="Anomaly", showlegend=False,
            ))

        # ── EVENT LOG ─────────────────────────────────────────────────────────
        if reset_residual:
            res_fig_update = _make_empty_residual()
            anomaly_y = [v if v > MAHAL_THRESHOLD else None for v in r_vals]
            res_fig_update.data[0].x = r_times
            res_fig_update.data[0].y = r_vals
            res_fig_update.data[1].x = r_times
            res_fig_update.data[1].y = [MAHAL_THRESHOLD] * len(r_times)
            res_fig_update.data[2].x = r_times
            res_fig_update.data[2].y = anomaly_y
        elif len(r_times) > prev_residual_len:
            new_times = r_times[prev_residual_len:]
            new_vals = r_vals[prev_residual_len:]
            res_extend = (
                {
                    "x": [new_times, new_times, new_times],
                    "y": [
                        new_vals,
                        [MAHAL_THRESHOLD] * len(new_times),
                        [v if v > MAHAL_THRESHOLD else None for v in new_vals],
                    ],
                },
                [0, 1, 2],
                MAX_RESIDUAL_POINTS,
            )

        next_render_state = {
            "residual_len": len(r_times),
        }

        level_cls  = {"alert": "ev-alert", "warn": "ev-warn",
                      "ok": "ev-ok",       "info": "ev-info"}
        level_icon = {"alert": "🚨", "warn": "⚠", "ok": "✓", "info": "●"}
        log_divs = [
            html.Div(
                className=f"ev-entry {level_cls.get(e['level'], 'ev-info')}",
                children=[
                    html.Span(level_icon.get(e["level"], "●"),
                              style={"fontSize": "11px", "flexShrink": "0"}),
                    html.Div([
                        html.Div(e["msg"],         className="ev-msg"),
                        html.Div(f"T+{e['time']}", className="ev-time"),
                    ]),
                ],
            )
            for e in ev_log[:20]
        ]

        # ── BANNER / BADGE ────────────────────────────────────────────────────
        d        = snap_kpi["mahal"]
        detected = snap_kpi["detected"]
        status   = snap_kpi["gps_status"]
        paused   = snap_kpi.get("paused", False)

        if paused:
            banner_cls    = "banner banner-warn"
            banner_text   = "PLAYBACK PAUSED · DATA STREAM HELD FOR INSPECTION"
            map_badge_txt = "PAUSED";       map_badge_cls = "badge badge-ok"
            res_badge_txt = "PAUSED";       res_badge_cls = "badge badge-ok"
        elif detected and status == "SPOOFED":
            banner_cls    = "banner banner-alert"
            banner_text   = (f"⚠ GPS SPOOFING DETECTED · d={d:.3f} > {MAHAL_THRESHOLD}σ"
                             f" · EKF HOLDING TRUE COURSE · PILOT NOTIFIED")
            map_badge_txt = "● ALERT";       map_badge_cls = "badge badge-alert"
            res_badge_txt = "⚠ THRESHOLD";   res_badge_cls = "badge badge-alert"
        elif status == "SUSPECT":
            banner_cls    = "banner banner-warn"
            banner_text   = (f"MONITORING · d={d:.3f} · SPOOFING IN PROGRESS")
            map_badge_txt = "● LIVE";        map_badge_cls = "badge badge-live"
            res_badge_txt = "3σ MONITOR";    res_badge_cls = "badge badge-live"
        else:
            banner_cls    = "banner banner-safe"
            banner_text   = (f"GNSS NOMINAL · EKF TRACKING · d={d:.3f} · PLAYBACK ACTIVE")
            map_badge_txt = "● LIVE";        map_badge_cls = "badge badge-live"
            res_badge_txt = "3σ MONITOR";    res_badge_cls = "badge badge-live"

        banner_time = elapsed_str(snap_kpi["elapsed_s"])
        clock_str   = datetime.now().strftime("%H:%M:%S")

        gps_col   = ({"color": C_ALERT} if status == "SPOOFED" else
                     {"color": C_WARN}  if status == "SUSPECT" else
                     {"color": C_EKF})
        mahal_col = ({"color": C_ALERT} if d > MAHAL_THRESHOLD else
                     {"color": C_WARN}  if d > 2.0 else
                     {"color": C_EKF})

        # ── KPI VALUES ────────────────────────────────────────────────────────
        ekf_e   = snap_kpi["ekf_error_m"]
        irs_e   = snap_kpi["irs_error_m"]
        gps_e   = snap_kpi["gps_error_m"]
        dets    = snap_kpi["detections"]
        ekf_cls = ("kpi-value c-cyan"  if ekf_e < 50  else
                   "kpi-value c-warn"  if ekf_e < 150 else "kpi-value c-alert")
        gps_cls = ("kpi-value c-ok"    if gps_e < 50  else
                   "kpi-value c-warn"  if gps_e < 300 else "kpi-value c-alert")
        det_cls = "kpi-value c-alert" if dets > 0 else "kpi-value"

        # CSV progress
        row_idx   = snap_kpi.get("row_index", 0)
        total_rows = snap_kpi.get("total_rows", 0)
        if total_rows > 0:
            progress_str = f"{row_idx}/{total_rows}"
        else:
            progress_str = "DEMO"
        spoof_led_cls = "spoof-led on" if status in ("SUSPECT", "SPOOFED") else "spoof-led"

        return (
            map_fig_update, res_fig_update, res_extend, log_divs,
            banner_cls, banner_text, banner_time, clock_str,
            status, gps_col,
            f"{ekf_e:.1f} m", f"{irs_e:.1f} m",
            f"{d:.3f}", mahal_col,
            snap_kpi["scenario"],
            f"{ekf_e:.1f} m", ekf_cls,
            f"{irs_e:.1f} m",
            f"{gps_e:.1f} m", gps_cls,
            str(dets), det_cls,
            f"False positives: {snap_kpi['false_positives']}",
            progress_str,
            map_badge_txt, map_badge_cls,
            res_badge_txt, res_badge_cls,
            spoof_led_cls,
            next_render_state,
        )

    # ── 5. RAW SENSOR TAB UPDATE ──────────────────────────────────────────────

    @app.callback(
        Output("raw-sensor-grid",  "children"),
        Output("csv-progress-bar", "style"),
        Input("interval",          "n_intervals"),
        State("active-tab",        "data"),
    )
    def update_raw_tab(_, active_tab):
        """
        Update the Raw Sensor Data tab every tick.
        Skip heavy render if the tab is not visible.
        """
        with state._lock:
            row_idx  = state.kpi.get("row_index", 0)
            total    = state.kpi.get("total_rows", 0)

        # Progress bar width
        pct = (row_idx / total * 100) if total > 0 else 0
        bar_style = {"width": f"{pct:.1f}%", "height": "100%",
                     "background": "#00c4d4", "borderRadius": "2px",
                     "transition": "width .5s linear"}

        if active_tab != "raw":
            return dash.no_update, bar_style

        with state._lock:
            snap = dict(state.raw_sensor)

        if not snap:
            placeholder = html.Div("Waiting for data…",
                                   style={"color": "#6b8aaa", "padding": "16px",
                                          "fontFamily": "JetBrains Mono",
                                          "fontSize": "12px"})
            return [placeholder], bar_style

        cells = []

        # Primary fields
        for key, label, unit in RAW_FIELDS_PRIMARY:
            val = snap.get(key, "—")
            # Highlight position and altitude fields
            highlight = key in ("latitude", "longitude", "altitude_m")
            cells.append(_make_sensor_cell(label, val, unit, highlight))

        # Extra fields — only show if present in the snapshot
        extras = [(k, l, u) for k, l, u in RAW_FIELDS_EXTRA if k in snap]
        if extras:
            cells.append(html.Div(
                "Additional Channels",
                style={"gridColumn": "1/-1", "fontSize": "9px", "color": "#3d5470",
                       "textTransform": "uppercase", "letterSpacing": ".07em",
                       "fontFamily": "JetBrains Mono", "padding": "6px 0 2px"},
            ))
            for key, label, unit in extras:
                cells.append(_make_sensor_cell(label, snap.get(key, "—"), unit))

        shown_keys = {key for key, _, _ in RAW_FIELDS_PRIMARY}
        shown_keys.update(key for key, _, _ in RAW_FIELDS_EXTRA)
        hidden_keys = {"dt_seconds"}
        unmapped = [
            key for key in snap.keys()
            if key not in shown_keys and key not in hidden_keys
        ]
        if unmapped:
            cells.append(html.Div(
                "CSV Metadata",
                style={"gridColumn": "1/-1", "fontSize": "9px", "color": "#3d5470",
                       "textTransform": "uppercase", "letterSpacing": ".07em",
                       "fontFamily": "JetBrains Mono", "padding": "6px 0 2px"},
            ))
            for key in unmapped:
                cells.append(_make_sensor_cell(_auto_label(key), snap.get(key, "â€”"), ""))

        return cells, bar_style
