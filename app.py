"""Flask web server for the CreditWise AI Loan Approval System."""

from __future__ import annotations

import os
from flask import Flask, jsonify, render_template, request

from ml_engine import create_engine

app = Flask(__name__)
engine = create_engine()


@app.route("/")
def index():
    """Render the single-page CreditWise frontend."""
    return render_template("index.html")


@app.route("/api/stats")
def api_stats():
    """Return high-level dataset statistics."""
    return jsonify(engine.get_stats())


@app.route("/api/analysis")
def api_analysis():
    """Return chart-ready exploratory data analysis series."""
    return jsonify(engine.get_analysis())


@app.route("/api/models")
def api_models():
    """Return benchmark metrics for all three trained classifiers."""
    return jsonify(engine.model_metrics)


@app.route("/api/radar_averages")
def api_radar_averages():
    """Return normalized average feature profile for approved applicants."""
    return jsonify({"averages": engine.get_radar_averages()})


@app.route("/api/random_sample")
def api_random_sample():
    """Return a random applicant record from the cleaned dataset."""
    try:
        return jsonify(engine.get_random_sample())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Predict loan approval using the primary Naive Bayes model."""
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(engine.predict(payload))
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/predict_all", methods=["POST"])
def api_predict_all():
    """Predict loan approval across KNN, Logistic Regression, and Naive Bayes."""
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(engine.predict_all(payload))
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/suggest", methods=["POST"])
def api_suggest():
    """Suggest actionable single-feature changes for rejected applications."""
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify({"suggestions": engine.suggest_improvements(payload)})
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
