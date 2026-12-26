"""
Phase 8: SQLite Database Integration
------------------------------------
This Flask application loads the pre-trained machine learning model from
`models/student_performance_model.pkl`, saves every successful prediction to
`student_performance.db` (SQLite), and serves both the dashboard and API:

- GET  /            -> Serves the dashboard HTML page (`templates/index.html`)
- GET  /health      -> JSON health check to confirm the backend and model are ready
- POST /predict     -> Predicts final exam marks, saves record in SQLite, returns JSON
- GET  /history     -> Returns saved prediction history (newest first) as JSON
- GET  /api/history -> Returns saved prediction history (newest first) as JSON

NOTE: This file does NOT retrain the model.
"""

import math
import sqlite3
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import BadRequest, HTTPException


# ---------------------------------------------------------------------------
# 1. Configuration, model loading, and database initialization
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "student_performance_model.pkl"
DB_PATH = PROJECT_ROOT / "student_performance.db"

# Allowed ranges for each of the 5 required input features.
# Dictionary format: "feature_name": (minimum_value, maximum_value)
FEATURE_RULES = {
    "attendance_percentage": (0.0, 100.0),
    "daily_study_hours": (0.0, 12.0),
    "previous_semester_marks": (0.0, 100.0),
    "internal_assessment_marks": (0.0, 100.0),
    "assignment_completion_percentage": (0.0, 100.0),
}

# Keep the exact column order expected by the trained model
FEATURE_COLUMNS = list(FEATURE_RULES.keys())

# Create the Flask application instance
app = Flask(__name__)

# Load the saved model ONCE when the server starts (faster than loading on
# every single request, and strictly avoids retraining the model).
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found at: {MODEL_PATH}. "
        "Please complete Phase 4 (run ml/train_model.py) first."
    )

model = joblib.load(MODEL_PATH)


# ---------------------------------------------------------------------------
# 2. SQLite database helpers
# ---------------------------------------------------------------------------
def get_db_connection() -> sqlite3.Connection:
    """Open a connection to the SQLite database with dict-like row access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the SQLite database file and predictions table if missing."""
    conn = get_db_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                attendance_percentage REAL NOT NULL,
                daily_study_hours REAL NOT NULL,
                previous_semester_marks REAL NOT NULL,
                internal_assessment_marks REAL NOT NULL,
                assignment_completion_percentage REAL NOT NULL,
                predicted_final_marks REAL NOT NULL,
                performance_category TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def save_prediction(
    cleaned_input: dict[str, float],
    predicted_marks: float,
    category: str,
) -> tuple[int, str]:
    """Save one completed prediction record and return (record_id, created_at)."""
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_db_connection()
    try:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                attendance_percentage,
                daily_study_hours,
                previous_semester_marks,
                internal_assessment_marks,
                assignment_completion_percentage,
                predicted_final_marks,
                performance_category,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cleaned_input["attendance_percentage"],
                cleaned_input["daily_study_hours"],
                cleaned_input["previous_semester_marks"],
                cleaned_input["internal_assessment_marks"],
                cleaned_input["assignment_completion_percentage"],
                predicted_marks,
                category,
                created_at,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid), created_at
    finally:
        conn.close()


def fetch_prediction_history() -> list[dict]:
    """Fetch all saved prediction records ordered newest first."""
    conn = get_db_connection()
    try:
        rows = conn.execute(
            """
            SELECT
                id,
                attendance_percentage,
                daily_study_hours,
                previous_semester_marks,
                internal_assessment_marks,
                assignment_completion_percentage,
                predicted_final_marks,
                performance_category,
                created_at
            FROM predictions
            ORDER BY id DESC
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


# Ensure the database and table exist before handling any requests
init_db()


# ---------------------------------------------------------------------------
# 3. Helper functions
# ---------------------------------------------------------------------------
def get_performance_category(marks: float) -> str:
    """Convert predicted marks (0-100) into a readable performance category."""
    if marks >= 85.0:
        return "Excellent"
    if marks >= 70.0:
        return "Good"
    if marks >= 50.0:
        return "Average"
    return "Needs Improvement"


def validate_student_input(data: object) -> tuple[dict | None, list[str]]:
    """
    Validate the incoming JSON payload for the /predict endpoint.

    Returns:
        (cleaned_values, errors)
        - cleaned_values: dict of validated float values if valid, else None
        - errors: list of plain-English error messages if invalid, else []
    """
    # Ensure the request body is a JSON object (Python dict), like {"a": 1}
    if not isinstance(data, dict):
        return None, ["Request body must be a JSON object containing the 5 student features."]

    cleaned: dict[str, float] = {}
    errors: list[str] = []

    for feature, (min_val, max_val) in FEATURE_RULES.items():
        # Check 1: Is the feature missing?
        if feature not in data:
            errors.append(f"'{feature}' is required.")
            continue

        raw_value = data[feature]

        # Check 2: Is the value null/None?
        if raw_value is None:
            errors.append(f"'{feature}' cannot be null.")
            continue

        # Check 3: Reject booleans (True/False are subclasses of int in Python)
        # and reject non-numeric types like strings, lists, or objects.
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            errors.append(f"'{feature}' must be a number (got {type(raw_value).__name__}).")
            continue

        numeric_value = float(raw_value)

        # Check 4: Reject special non-finite numbers like NaN or Infinity
        if not math.isfinite(numeric_value):
            errors.append(f"'{feature}' must be a finite number.")
            continue

        # Check 5: Ensure the number is within the allowed range
        if numeric_value < min_val or numeric_value > max_val:
            errors.append(
                f"'{feature}' must be between {min_val:g} and {max_val:g} (got {numeric_value:g})."
            )
            continue

        cleaned[feature] = numeric_value

    if errors:
        return None, errors

    return cleaned, []


# ---------------------------------------------------------------------------
# 4. API Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    """Serve the Student Performance Predictor dashboard page."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    """JSON health check to confirm that the backend and model are ready."""
    return (
        jsonify(
            {
                "status": "running",
                "message": "Student Performance Predictor API is running.",
                "model_loaded": model is not None,
                "database_ready": DB_PATH.exists(),
                "endpoints": {
                    "dashboard": "GET /",
                    "health_check": "GET /health",
                    "predict": "POST /predict",
                    "history": "GET /history",
                    "api_history": "GET /api/history",
                },
                "required_features": FEATURE_COLUMNS,
            }
        ),
        200,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Predict final exam marks from JSON input containing 5 student features."""
    # Check that the client sent JSON data
    if not request.is_json:
        return (
            jsonify(
                {
                    "error": "Invalid Content-Type",
                    "message": "Please send JSON data with header 'Content-Type: application/json'.",
                }
            ),
            400,
        )

    # Parse the JSON body safely (handles malformed JSON syntax)
    try:
        payload = request.get_json()
    except BadRequest:
        return (
            jsonify(
                {
                    "error": "Invalid JSON",
                    "message": "The request body could not be parsed as valid JSON.",
                }
            ),
            400,
        )

    # Validate all five features
    cleaned_input, errors = validate_student_input(payload)
    if errors:
        return (
            jsonify(
                {
                    "error": "Validation failed",
                    "details": errors,
                }
            ),
            400,
        )

    # Build a 1-row DataFrame with exact column names so Scikit-learn matches
    # the feature names learned during Phase 4 training.
    input_df = pd.DataFrame([cleaned_input], columns=FEATURE_COLUMNS)

    # Make the prediction using the pre-trained model
    raw_prediction = float(model.predict(input_df)[0])

    # Keep prediction safely inside 0-100 and round to 2 decimal places
    predicted_marks = round(max(0.0, min(100.0, raw_prediction)), 2)

    # Assign a readable performance category based on the rounded marks
    category = get_performance_category(predicted_marks)

    # Save the successful prediction into SQLite
    record_id, created_at = save_prediction(cleaned_input, predicted_marks, category)

    return (
        jsonify(
            {
                "id": record_id,
                "input": cleaned_input,
                "predicted_final_exam_marks": predicted_marks,
                "performance_category": category,
                "created_at": created_at,
                "note": "Prediction is based on a model trained on synthetic data.",
            }
        ),
        200,
    )


@app.route("/history", methods=["GET"])
def history():
    """Return saved prediction records in newest-first order as JSON."""
    records = fetch_prediction_history()
    return (
        jsonify(
            {
                "count": len(records),
                "predictions": records,
            }
        ),
        200,
    )


@app.route("/api/history", methods=["GET"])
def api_history():
    """API alias returning saved prediction history as JSON (newest first)."""
    records = fetch_prediction_history()
    return (
        jsonify(
            {
                "count": len(records),
                "predictions": records,
            }
        ),
        200,
    )


# ---------------------------------------------------------------------------
# 5. Global JSON error handlers
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def handle_not_found(_error):
    """Return JSON instead of an HTML page when a route does not exist."""
    return (
        jsonify(
            {
                "error": "Not found",
                "message": (
                    "The requested endpoint does not exist. Use GET /, "
                    "GET /health, GET /history, GET /api/history, or POST /predict."
                ),
            }
        ),
        404,
    )


@app.errorhandler(405)
def handle_method_not_allowed(_error):
    """Return JSON when a route is called with the wrong HTTP method."""
    return (
        jsonify(
            {
                "error": "Method not allowed",
                "message": "Use GET for '/', '/health', '/history', '/api/history', and POST for '/predict'.",
            }
        ),
        405,
    )


@app.errorhandler(Exception)
def handle_unexpected_error(error):
    """Catch unexpected server errors and return a clean JSON response."""
    if isinstance(error, HTTPException):
        return (
            jsonify(
                {
                    "error": error.name,
                    "message": error.description,
                }
            ),
            error.code,
        )

    app.logger.exception("Unexpected server error: %s", error)
    return (
        jsonify(
            {
                "error": "Internal server error",
                "message": "An unexpected error occurred while processing the request.",
            }
        ),
        500,
    )


# ---------------------------------------------------------------------------
# 6. Run the Flask development server
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # debug=False avoids loading the model twice via Flask's auto-reloader.
    app.run(host="127.0.0.1", port=5000, debug=False)
