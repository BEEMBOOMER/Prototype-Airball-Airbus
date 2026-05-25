"""
Dashboard layout, figures, and inline styling.
"""

from dash import dcc, html
import plotly.graph_objects as go

from config import UPDATE_INTERVAL_MS, MAHAL_THRESHOLD, DEFAULT_SPEED_MULT

# ── AVIONICS DARK-THEME PALETTE ───────────────────────────────────────────────
C_EKF   = "#00c4d4"
C_SURROGATE = "#ffd166"
C_SPOOF = "#ff3b5c"
C_IRS   = "#6e8caa"
C_TRUTH = "#2ecc71"
C_WARN  = "#f5a623"
C_ALERT = "#ff3b5c"
C_BG    = "#080c12"
C_SURF  = "#0d1420"
C_TEXT  = "#d6e4f5"
C_MUTED = "#6b8aaa"
C_GRID  = "#1e2d42"

# Temporary dashboard toggle: keep surrogate calculations running, but hide its
# map traces until we want the plot back.
HIDE_SURROGATE_PLOT = True


def _make_empty_map() -> go.Figure:
    fig = go.Figure()
    for name, color, width in [
        ("Truth", C_TRUTH, 1.2),
        ("EKF", C_EKF, 2.5),
        ("Surrogate", C_SURROGATE, 2.0),
        ("GPS", C_SPOOF, 2.0),
        ("IRS", C_IRS, 1.8),
    ]:
        hide_trace = HIDE_SURROGATE_PLOT and name == "Surrogate"
        fig.add_trace(go.Scattermapbox(
            lat=[], lon=[], mode="lines",
            line=dict(width=width, color=color), name=name, uid=name,
            visible=False if hide_trace else True,
            showlegend=False if hide_trace else True,
            hovertemplate=f"{name}<br>Lat: %{{lat:.5f}}<br>Lon: %{{lon:.5f}}",
        ))
        fig.add_trace(go.Scattermapbox(
            lat=[], lon=[], mode="markers",
            marker=dict(size=11, color=color),
            name=f"{name} position", uid=f"{name}-position",
            visible=False if hide_trace else True,
            showlegend=False,
            hovertemplate=f"{name}<br>Lat: %{{lat:.5f}}<br>Lon: %{{lon:.5f}}",
        ))
    fig.update_layout(
        mapbox=dict(style="open-street-map",
                    center=dict(lat=-27.47, lon=153.02), zoom=8),
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor=C_BG, plot_bgcolor=C_BG,
        legend=dict(bgcolor="rgba(13,20,32,0.9)", bordercolor=C_GRID,
                    borderwidth=1, font=dict(color=C_TEXT,
                    family="JetBrains Mono", size=10)),
        uirevision="map",
    )
    return fig


def _make_empty_residual() -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[], y=[], mode="lines",
        fill="tozeroy", fillcolor="rgba(0,196,212,0.06)",
        line=dict(color=C_EKF, width=1.8), name="Mahalanobis d",
    ))
    fig.add_trace(go.Scatter(
        x=[], y=[], mode="lines",
        line=dict(color=C_ALERT, width=1.2, dash="dot"),
        name=f"3σ = {MAHAL_THRESHOLD}",
    ))
    fig.add_trace(go.Scatter(
        x=[], y=[], mode="lines",
        fill="tozeroy", fillcolor="rgba(255,59,92,0.10)",
        line=dict(color="rgba(255,59,92,0.5)", width=0),
        name="Anomaly", showlegend=False,
    ))
    fig.update_layout(
        paper_bgcolor=C_BG, plot_bgcolor=C_SURF,
        margin=dict(l=50, r=30, t=10, b=40),
        xaxis=dict(gridcolor=C_GRID, color=C_MUTED,
                   tickfont=dict(family="JetBrains Mono", size=9, color=C_MUTED),
                   title=dict(text="Elapsed (MM:SS)",
                              font=dict(size=9, color=C_MUTED)),
                   zeroline=False),
        yaxis=dict(gridcolor=C_GRID, color=C_MUTED,
                   tickfont=dict(family="JetBrains Mono", size=9, color=C_MUTED),
                   title=dict(text="Mahalanobis d",
                              font=dict(size=9, color=C_MUTED)),
                   zeroline=False, rangemode="tozero"),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0,
                    font=dict(color=C_TEXT, family="JetBrains Mono", size=9),
                    orientation="h", x=0, y=1.08),
        uirevision="residual",
    )
    return fig


# ── INLINE CSS ────────────────────────────────────────────────────────────────
DASHBOARD_CSS = f"""
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Inter', 'Segoe UI', sans-serif;
    background: {C_BG}; color: {C_TEXT}; font-size: 13px;
  }}
  .mono {{ font-family: 'JetBrains Mono', 'Fira Code', monospace; }}
  .banner {{
    display: flex; align-items: center; gap: 10px;
    padding: 6px 16px; font-size: 11px; font-weight: 600;
    letter-spacing: .06em; font-family: 'JetBrains Mono', monospace;
    border-bottom: 1px solid {C_GRID};
  }}
  .banner-dot {{
    width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0;
    animation: pulse 1.4s ease-in-out infinite;
  }}
  .banner-safe  {{ background: rgba(46,204,113,.08); color: #2ecc71; }}
  .banner-safe  .banner-dot {{ background: #2ecc71; }}
  .banner-warn  {{ background: rgba(245,166,35,.10); color: {C_WARN}; }}
  .banner-warn  .banner-dot {{ background: {C_WARN}; }}
  .banner-alert {{ background: rgba(255,59,92,.12);  color: {C_ALERT}; }}
  .banner-alert .banner-dot {{ background: {C_ALERT}; }}
  @keyframes pulse {{
    0%,100% {{ opacity:1; transform:scale(1); }}
    50%      {{ opacity:.5; transform:scale(.8); }}
  }}
  .scenario-row {{
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    padding: 6px 12px; border-bottom: 1px solid {C_GRID};
  }}
  .scen-btn {{
    background: {C_SURF}; border: 1px solid {C_GRID}; color: {C_MUTED};
    padding: 4px 12px; border-radius: 4px; font-size: 11px; cursor: pointer;
    font-family: 'JetBrains Mono', monospace; letter-spacing: .04em;
    transition: all .15s ease;
  }}
  .scen-btn:hover {{ border-color: {C_EKF}; color: {C_EKF}; }}
  .pause-btn {{
    background: {C_SURF}; border: 1px solid {C_GRID}; color: {C_TEXT};
    padding: 4px 12px; border-radius: 4px; font-size: 11px; cursor: pointer;
    font-family: 'JetBrains Mono', monospace; letter-spacing: .04em;
    transition: all .15s ease;
  }}
  .pause-btn.paused {{
    border-color: {C_WARN}; color: {C_WARN};
    box-shadow: 0 0 10px rgba(245,166,35,.24);
  }}
  .spoof-led {{
    width: 10px; height: 10px; border-radius: 50%;
    border: 1px solid {C_GRID}; background: #253247;
    box-shadow: none; transition: all .18s ease;
  }}
  .spoof-led.on {{
    border-color: {C_ALERT}; background: {C_ALERT};
    box-shadow: 0 0 8px rgba(255,59,92,.95), 0 0 18px rgba(255,59,92,.45);
  }}
  .speed-label {{
    font-size: 9px; color: #3d5470; text-transform: uppercase;
    letter-spacing: .07em; font-family: 'JetBrains Mono', monospace;
    white-space: nowrap;
  }}
  .speed-control {{
    margin-left: auto; display: flex; align-items: center; gap: 10px;
    flex: 1 1 360px; min-width: 320px; max-width: 520px;
  }}
  .speed-slider-wrap {{
    flex: 1 1 280px; min-width: 260px; padding: 0 6px;
  }}
  .kpi-row {{
    display: flex; gap: 8px; padding: 8px 12px;
    border-bottom: 1px solid {C_GRID};
  }}
  .kpi-card {{
    flex: 1; background: {C_SURF}; border: 1px solid {C_GRID};
    border-radius: 6px; padding: 8px 12px;
  }}
  .kpi-label {{ font-size:9px; color:#3d5470; text-transform:uppercase;
                letter-spacing:.07em; font-family:'JetBrains Mono',monospace; }}
  .kpi-value {{ font-size:20px; font-weight:700; font-family:'JetBrains Mono',monospace;
                line-height:1.2; margin:2px 0; }}
  .kpi-sub   {{ font-size:9px; color:{C_MUTED}; }}
  .c-cyan  {{ color:{C_EKF}; }}
  .c-warn  {{ color:{C_WARN}; }}
  .c-alert {{ color:{C_ALERT}; }}
  .c-ok    {{ color:#2ecc71; }}
  .c-muted {{ color:{C_MUTED}; }}
  .panel-header {{
    display:flex; align-items:center; justify-content:space-between;
    padding:8px 12px; border-bottom:1px solid {C_GRID}; flex-shrink:0;
  }}
  .panel-title {{ font-size:11px; font-weight:600; letter-spacing:.04em; }}
  .badge {{
    font-size:9px; font-weight:700; letter-spacing:.06em;
    padding:2px 7px; border-radius:3px;
    font-family:'JetBrains Mono',monospace;
  }}
  .badge-live  {{ background:rgba(0,196,212,.15); color:{C_EKF}; }}
  .badge-alert {{ background:rgba(255,59,92,.2);  color:{C_ALERT}; }}
  .badge-ok    {{ background:rgba(46,204,113,.15); color:#2ecc71; }}
  .event-log {{ display:flex; flex-direction:column; gap:3px; }}
  .ev-entry {{
    display:flex; align-items:flex-start; gap:6px;
    padding:4px 6px; border-radius:4px; font-size:11px;
  }}
  .ev-alert {{ background:rgba(255,59,92,.08);  border-left:2px solid {C_ALERT}; }}
  .ev-warn  {{ background:rgba(245,166,35,.08); border-left:2px solid {C_WARN}; }}
  .ev-ok    {{ background:rgba(46,204,113,.06); border-left:2px solid #2ecc71; }}
  .ev-info  {{ background:rgba(0,196,212,.04);  border-left:2px solid {C_GRID}; }}
  .ev-msg   {{ font-size:11px; line-height:1.4; }}
  .ev-time  {{ font-size:9px; color:{C_MUTED}; font-family:'JetBrains Mono',monospace; }}
  /* Tab styles */
  .tab-bar {{
    display:flex; gap:0; border-bottom:1px solid {C_GRID};
    background:{C_SURF};
  }}
  .tab-btn {{
    padding:8px 20px; font-size:11px; font-weight:600; letter-spacing:.04em;
    background:transparent; border:none; border-bottom:2px solid transparent;
    color:{C_MUTED}; cursor:pointer; transition:all .15s;
    font-family:'JetBrains Mono',monospace;
  }}
  .tab-btn:hover {{ color:{C_TEXT}; }}
  .tab-btn.active {{ color:{C_EKF}; border-bottom-color:{C_EKF}; }}
  /* Raw sensor table */
  .sensor-grid {{
    display:grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap:6px; padding:10px;
  }}
  .sensor-cell {{
    background:{C_SURF}; border:1px solid {C_GRID}; border-radius:5px;
    padding:7px 10px;
  }}
  .sensor-cell-label {{
    font-size:9px; color:#3d5470; text-transform:uppercase; letter-spacing:.06em;
    font-family:'JetBrains Mono',monospace; margin-bottom:2px;
  }}
  .sensor-cell-value {{
    font-size:14px; font-weight:700; font-family:'JetBrains Mono',monospace;
    color:{C_TEXT};
  }}
  .sensor-cell-unit {{
    font-size:9px; color:{C_MUTED}; font-family:'JetBrains Mono',monospace;
  }}
  /* Progress bar */
  .progress-bar-outer {{
    height:3px; background:{C_GRID}; margin:0 12px 6px;
    border-radius:2px; overflow:hidden;
  }}
  .progress-bar-inner {{
    height:100%; background:{C_EKF}; border-radius:2px;
    transition:width .5s linear;
  }}
"""


def build_layout() -> html.Div:
    """Build and return the complete Dash layout tree."""
    return html.Div(style={"background": C_BG, "minHeight": "100vh"}, children=[

        # ── TOPBAR ────────────────────────────────────────────────────────────
        html.Div(style={
            "display": "flex", "alignItems": "center", "gap": "16px",
            "padding": "0 16px", "height": "48px",
            "background": C_SURF, "borderBottom": f"1px solid {C_GRID}",
        }, children=[
            # Logo
            html.Div(style={"width": "28px", "height": "28px", "flexShrink": "0"},
                     children=[html.Div(style={
                         "width": "28px", "height": "28px",
                         "border": f"1.5px solid {C_EKF}", "borderRadius": "50%",
                         "display": "flex", "alignItems": "center", "justifyContent": "center",
                     }, children=[html.Div(style={
                         "width": "16px", "height": "16px",
                         "border": f"1.5px solid {C_EKF}", "borderRadius": "50%",
                         "display": "flex", "alignItems": "center", "justifyContent": "center",
                     }, children=[html.Div(style={
                         "width": "5px", "height": "5px",
                         "background": C_EKF, "borderRadius": "50%",
                     })])])]),
            html.Div([
                html.Div("AirBall GNSS Anti-Spoofing",
                         style={"fontWeight": "600", "fontSize": "13px"}),
                html.Div("EKF + Surrogate Model",
                         style={"fontSize": "10px", "color": C_MUTED,
                                "fontFamily": "JetBrains Mono", "letterSpacing": ".04em",
                                "textTransform": "uppercase"}),
            ]),
            html.Div(style={"width": "1px", "height": "24px", "background": C_GRID}),
            *[html.Div([
                html.Div(lbl, style={"fontSize": "9px", "color": "#3d5470",
                                     "textTransform": "uppercase", "letterSpacing": ".07em",
                                     "fontFamily": "JetBrains Mono"}),
                html.Div("—", id=el_id, style={"fontSize": "12px",
                                                "fontFamily": "JetBrains Mono",
                                                "fontWeight": "600", "color": col})
            ]) for lbl, el_id, col in [
                ("GPS Status",    "hdr-gps",   C_EKF),
                ("EKF Error",     "hdr-ekf",   C_TEXT),
                ("IRS Drift",     "hdr-irs",   C_WARN),
                ("Mahalanobis d", "hdr-mahal", C_EKF),
                ("Scenario",      "hdr-scen",  C_TEXT),
            ]],
            html.Div(id="topbar-clock", className="mono",
                     style={"marginLeft": "auto", "fontSize": "15px",
                            "fontWeight": "700", "minWidth": "72px", "textAlign": "right"}),
        ]),

        # ── ALERT BANNER ──────────────────────────────────────────────────────
        html.Div(id="alert-banner", className="banner banner-safe", children=[
            html.Div(className="banner-dot"),
            html.Span(id="banner-text",
                      children="GNSS NOMINAL · EKF TRACKING · ALL SYSTEMS OPERATIONAL"),
            html.Span(id="banner-time", style={"marginLeft": "auto", "opacity": ".7"}),
        ]),

        # ── SCENARIO CONTROLS + SPEED SLIDER ──────────────────────────────────
        html.Div(className="scenario-row", children=[
            html.Div("SCENARIO:", style={
                "fontSize": "9px", "color": "#3d5470", "fontFamily": "JetBrains Mono",
                "alignSelf": "center", "textTransform": "uppercase", "letterSpacing": ".07em",
            }),
            *[html.Button(lbl, id=f"btn-{sid}", className="scen-btn", n_clicks=0)
              for lbl, sid in [("Clean Flight", "clean"), ("Gradual Drift", "drift"),
                                ("Step-Jump", "jump"),    ("Multi-Axis",    "multi")]],
            html.Div(id="active-scenario-label", style={
                "fontSize": "10px", "color": C_EKF, "fontFamily": "JetBrains Mono",
                "fontWeight": "600", "marginLeft": "8px", "alignSelf": "center",
            }),
            html.Div(id="spoof-led", className="spoof-led",
                     title="Spoofing simulation indicator"),
            html.Button("Pause", id="btn-pause", className="pause-btn", n_clicks=0),
            # ── Speed Multiplier ──────────────────────────────────────────────
            html.Div(className="speed-control", children=[
                html.Div("SPEED:", className="speed-label"),
                html.Div(className="speed-slider-wrap", children=[
                dcc.Slider(
                    id="speed-slider",
                    min=1, max=30, step=1, value=DEFAULT_SPEED_MULT,
                    marks={i: {"label": f"{i}×",
                               "style": {"color": C_MUTED, "fontSize": "9px"}}
                           for i in [1, 5, 10, 20, 30]},
                    tooltip={"placement": "top", "always_visible": False},
                    updatemode="mouseup",
                    className="mono",
                ),
                ]),
                html.Div(id="speed-label-display", children=f"{DEFAULT_SPEED_MULT}×",
                         style={"fontSize": "14px", "fontWeight": "700",
                                "fontFamily": "JetBrains Mono", "color": C_EKF,
                                "minWidth": "28px", "textAlign": "right"}),
            ]),
        ]),

        # ── KPI STRIP ─────────────────────────────────────────────────────────
        html.Div(className="kpi-row", children=[
            html.Div(className="kpi-card", children=[
                html.Div("EKF Position Error", className="kpi-label"),
                html.Div("—", id="kpi-ekf", className="kpi-value c-cyan"),
                html.Div("Target < 50 m GPS-free", className="kpi-sub"),
            ]),
            html.Div(className="kpi-card", children=[
                html.Div("IRS Drift", className="kpi-label"),
                html.Div("—", id="kpi-irs", className="kpi-value c-warn"),
                html.Div("0.62 NM/hr dead-reckoning", className="kpi-sub"),
            ]),
            html.Div(className="kpi-card", children=[
                html.Div("Spoofed GPS Error", className="kpi-label"),
                html.Div("—", id="kpi-gps", className="kpi-value c-muted"),
                html.Div("vs ground truth", className="kpi-sub"),
            ]),
            html.Div(className="kpi-card", children=[
                html.Div("Detections", className="kpi-label"),
                html.Div("0", id="kpi-det", className="kpi-value"),
                html.Div(id="kpi-fp", children="False positives: 0", className="kpi-sub"),
            ]),
            html.Div(className="kpi-card", children=[
                html.Div("CSV Progress", className="kpi-label"),
                html.Div(id="kpi-progress", children="—", className="kpi-value c-muted"),
                html.Div(id="kpi-speed", children="Speed: 1×", className="kpi-sub"),
            ]),
        ]),

        # ── TAB BAR ───────────────────────────────────────────────────────────
        html.Div(className="tab-bar", children=[
            html.Button("Flight Tracks", id="tab-btn-flight", className="tab-btn active",
                        n_clicks=0),
            html.Button("Raw Sensor Data", id="tab-btn-raw", className="tab-btn",
                        n_clicks=0),
        ]),

        # ── TAB CONTENT: FLIGHT TRACKS (Tab 1) ────────────────────────────────
        html.Div(id="tab-flight", style={
            "display": "grid", "gridTemplateColumns": "1fr 340px",
            "gap": "8px", "padding": "8px 12px",
            "height": "calc(100vh - 270px)", "minHeight": "400px",
        }, children=[

            # LEFT: MAP
            html.Div(style={
                "background": C_SURF, "border": f"1px solid {C_GRID}",
                "borderRadius": "8px", "overflow": "hidden",
                "display": "flex", "flexDirection": "column",
            }, children=[
                html.Div(className="panel-header", children=[
                    html.Div(className="panel-title",
                             children=[html.Span("Flight Tracks"),
                                       " · Ground Truth + Live Estimates"]),
                    html.Div("● LIVE", id="map-badge", className="badge badge-live"),
                ]),
                dcc.Graph(
                    id="map-graph", figure=_make_empty_map(),
                    config={"scrollZoom": True, "displayModeBar": False},
                    style={"flex": "1", "minHeight": "0"},
                ),
            ]),

            # RIGHT: Residual + event log
            html.Div(style={"display": "flex", "flexDirection": "column", "gap": "8px"},
                     children=[
                html.Div(style={
                    "flex": "1.2", "background": C_SURF, "border": f"1px solid {C_GRID}",
                    "borderRadius": "8px", "overflow": "hidden",
                    "display": "flex", "flexDirection": "column",
                }, children=[
                    html.Div(className="panel-header", children=[
                        html.Div(className="panel-title",
                                 children=[html.Span("Innovation Residual"),
                                           " · Mahalanobis d"]),
                        html.Div("3σ MONITOR", id="residual-badge",
                                 className="badge badge-live"),
                    ]),
                    dcc.Graph(
                        id="residual-chart", figure=_make_empty_residual(),
                        config={"displayModeBar": False},
                        style={"flex": "1", "minHeight": "0"},
                    ),
                ]),
                html.Div(style={
                    "flex": "1", "background": C_SURF, "border": f"1px solid {C_GRID}",
                    "borderRadius": "8px", "overflow": "hidden",
                    "display": "flex", "flexDirection": "column",
                }, children=[
                    html.Div(className="panel-header", children=[
                        html.Div(className="panel-title", children=[html.Span("Event Log")]),
                        html.Div("LIVE", className="badge badge-live"),
                    ]),
                    html.Div(id="event-log-panel", className="event-log",
                             style={"padding": "6px", "flex": "1", "overflowY": "auto"}),
                ]),
            ]),
        ]),

        # ── TAB CONTENT: RAW SENSOR DATA (Tab 2) ──────────────────────────────
        html.Div(id="tab-raw", style={
            "display": "none",    # hidden by default; toggled by tab callback
            "padding": "8px 12px",
            "height": "calc(100vh - 270px)", "overflowY": "auto",
        }, children=[
            html.Div(style={
                "background": C_SURF, "border": f"1px solid {C_GRID}",
                "borderRadius": "8px", "overflow": "hidden",
            }, children=[
                html.Div(className="panel-header", children=[
                    html.Div(className="panel-title",
                             children="Raw Sensor Values · Live from CSV (current row)"),
                    html.Div("● LIVE", className="badge badge-live"),
                ]),
                # Progress bar (shows CSV playback position)
                html.Div(className="progress-bar-outer", children=[
                    html.Div(id="csv-progress-bar", className="progress-bar-inner",
                             style={"width": "0%"}),
                ]),
                # Sensor grid — populated by callback
                html.Div(id="raw-sensor-grid", className="sensor-grid"),
            ]),
        ]),

        # ── SHARED HIDDEN COMPONENTS ──────────────────────────────────────────
        dcc.Interval(id="interval", interval=UPDATE_INTERVAL_MS, n_intervals=0),
        dcc.Store(id="current-scenario", data="clean"),
        dcc.Store(id="active-tab", data="flight"),   # "flight" | "raw"
        dcc.Store(id="render-state", data={}),
    ])
