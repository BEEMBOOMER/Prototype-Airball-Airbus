"""
Dashboard application entry point.

Run:
    python Dashboard/app.py
"""

import sys
import threading

import dash

from config import DASH_HOST, DASH_PORT, DASH_DEBUG, RESULTS_DIR, DATA_SOURCE
import shared_state as state
from simulator import init_simulator, reset_demo_state
from layout import build_layout, DASHBOARD_CSS
from callbacks import register_callbacks
from ingestion import _data_ingestion_loop

# ── CREATE DASH APP ───────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    title="DTN · GNSS Anti-Spoofing",
    update_title=None,
)

# Inject the avionics dark-theme CSS globally via index_string.
# Standard Dash pattern for styles that apply to the whole page.
app.index_string = f"""<!DOCTYPE html>
<html>
  {{%metas%}}
  <title>{{%title%}}</title>
  {{%favicon%}}
  {{%css%}}
  <style>{DASHBOARD_CSS}</style>
</html>
<body>
  {{%app_entry%}}
  {{%config%}}
  {{%scripts%}}
  {{%renderer%}}
</body>
</html>"""

app.layout = build_layout()
register_callbacks(app)


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  AirBall Dashboard")
    print("=" * 70)

    # Ensure every server process starts from an empty dashboard state.
    state.reset_runtime_state()
    reset_demo_state()

    # Load JSBSim CSV (or fall back to demo if file not found)
    init_simulator()

    # Start the background ingestion daemon thread.
    # Daemon = True means it exits automatically when the main process exits.
    threading.Thread(
        target=_data_ingestion_loop,
        daemon=True,
        name="ingestion",
    ).start()
    print(f"[startup] Ingestion thread started")
    print(f"[startup] DATA_SOURCE  = '{DATA_SOURCE}'")
    print(f"[startup] Results CSV  -> {RESULTS_DIR}/")
    print(f"[startup] Dashboard    -> http://localhost:{DASH_PORT}")
    print()

    # Python 3.12+ removed pkgutil.find_loader which Dash debug mode uses.
    # Safe to use debug=True on 3.11, but False is always more stable.
    safe_debug = DASH_DEBUG and sys.version_info < (3, 12)
    app.run(host=DASH_HOST, port=DASH_PORT, debug=safe_debug, use_reloader=False)
