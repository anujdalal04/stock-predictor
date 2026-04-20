"""
app.py
------
Flask backend for the Stock Price Prediction API.

Endpoints:
  GET  /          → serves the frontend
  POST /predict   → returns predicted next-day closing price
  GET  /health    → service health check

Usage:
  python app.py                    (dev)
  gunicorn -w 4 -b 0.0.0.0:5000 app:app  (prod)
"""

import os
import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

# ──────────────────────────────────────────────
# App setup
# ──────────────────────────────────────────────
app = Flask(__name__)
CORS(app)   # Allow cross-origin requests (useful for local dev)

# ──────────────────────────────────────────────
# Model loading (done ONCE at startup)
# ──────────────────────────────────────────────
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "model", "model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "model", "scaler.pkl")

try:
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("[STARTUP] Model and scaler loaded successfully.")
except FileNotFoundError as e:
    model  = None
    scaler = None
    print(f"[WARN] Model not found ({e}). Run model/train_model.py first.")


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────
@app.route("/")
def index():
    """Serve the minimal frontend."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    """Service health check — useful for CI/CD and load-balancer probes."""
    status = "ok" if model is not None else "model_not_loaded"
    return jsonify({"status": status}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict next-day closing price.

    Request JSON:
    {
        "open":   <float>,
        "high":   <float>,
        "low":    <float>,
        "volume": <float>
    }

    Response JSON (success):
    {
        "predicted_close": <float>,
        "inputs": { ... }
    }

    Response JSON (error):
    {
        "error": "<message>"
    }
    """
    # ── Guard: model loaded? ──────────────────
    if model is None or scaler is None:
        return jsonify({
            "error": "Model not loaded. Run model/train_model.py first."
        }), 503

    # ── Guard: valid JSON body? ───────────────
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    # ── Parse & validate fields ───────────────
    required = ["open", "high", "low", "volume"]
    missing  = [f for f in required if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        open_   = float(data["open"])
        high    = float(data["high"])
        low     = float(data["low"])
        volume  = float(data["volume"])
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid numeric value: {e}"}), 400

    # ── Basic sanity checks ───────────────────
    if high < low:
        return jsonify({"error": "High price cannot be less than Low price."}), 422
    if volume < 0:
        return jsonify({"error": "Volume cannot be negative."}), 422

    # ── Inference ─────────────────────────────
    X    = np.array([[open_, high, low, volume]])
    X_s  = scaler.transform(X)
    pred = float(model.predict(X_s)[0])

    return jsonify({
        "predicted_close": round(pred, 4),
        "inputs": {
            "open": open_,
            "high": high,
            "low":  low,
            "volume": volume
        }
    }), 200


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    port  = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
