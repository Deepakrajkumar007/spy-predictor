"""
app.py — Flask API for SPY Predictor Dashboard
===============================================
Serves the frontend and exposes a JSON API backed
by the real OLS backtest engine in backtest.py.

Usage:
    python app.py

Then open:  http://localhost:5000
"""

import json
from flask import Flask, jsonify, request, render_template
from backtest import run_backtest, FEATURE_LABELS

app = Flask(__name__)

# ── Cache results so we don't re-download on every request ──────────────────
_cache: dict = {}


def get_results(features=None):
    key = ",".join(sorted(features)) if features else "default"
    if key not in _cache:
        _cache[key] = run_backtest(features=features)
    return _cache[key]


# ── ROUTES ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/run", methods=["POST"])
def api_run():
    """
    POST /api/run
    Body (JSON, optional): { "features": ["nikkei", "dax", "hsi"] }
    Returns the full backtest result dict.
    """
    body     = request.get_json(silent=True) or {}
    features = body.get("features") or None

    try:
        results = get_results(features)
        return jsonify({"ok": True, "data": results})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/features", methods=["GET"])
def api_features():
    """GET /api/features — returns all available feature keys and labels."""
    return jsonify({
        "features": [
            {"key": k, "label": v}
            for k, v in FEATURE_LABELS.items()
        ]
    })


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    """POST /api/refresh — clears the cache and re-runs the default backtest."""
    _cache.clear()
    try:
        results = get_results()
        return jsonify({"ok": True, "data": results})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


# ── ENTRY ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting SPY Predictor server...")
    print("Open http://localhost:5000 in your browser.\n")
    # Pre-warm the cache on startup
    print("Running backtest (this may take ~30s on first run)...")
    get_results()
    print("Backtest ready. Server is live.\n")
    app.run(debug=True, port=5000)
