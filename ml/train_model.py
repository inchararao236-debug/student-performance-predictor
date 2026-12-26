"""
Phase 4: Machine Learning Model Training
----------------------------------------
This script trains a RandomForestRegressor to predict `final_exam_marks`
using five academic input features from `data/student_performance.csv`.

Important Note:
The dataset is synthetic (artificially generated in Phase 3), so the
evaluation metrics only show how well the model learned the synthetic
pattern — they do NOT prove real-world prediction accuracy.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# 1. Configuration and file paths
# ---------------------------------------------------------------------------
RANDOM_SEED = 42  # Keeps the train/test split and model training reproducible

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "student_performance.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "student_performance_model.pkl"

# Input columns (features) the model is allowed to learn from.
# NOTE: `student_id` is intentionally excluded because an ID number has no
# meaningful relationship with exam performance.
FEATURE_COLUMNS = [
    "attendance_percentage",
    "daily_study_hours",
    "previous_semester_marks",
    "internal_assessment_marks",
    "assignment_completion_percentage",
]

# Target column (what we want the model to predict)
TARGET_COLUMN = "final_exam_marks"


def main() -> None:
    # -----------------------------------------------------------------------
    # 2. Load the dataset (read-only; we never modify the CSV file)
    # -----------------------------------------------------------------------
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset: {DATA_PATH}")
    print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")

    # Quick safety check to confirm required columns exist
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Separate inputs (X) and target output (y)
    # X is a 2D table (DataFrame) of the 5 features; y is a 1D column (Series)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    print(f"\nInput features ({len(FEATURE_COLUMNS)}): {FEATURE_COLUMNS}")
    print(f"Target column: {TARGET_COLUMN}")
    print("Excluded column: student_id")

    # -----------------------------------------------------------------------
    # 3. Split data into 80% training and 20% testing
    # -----------------------------------------------------------------------
    # Splitting BEFORE training prevents "data leakage" — the test set stays
    # completely hidden while the model learns, giving us a fair exam score.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,          # 20% for testing, 80% for training
        random_state=RANDOM_SEED,
    )

    print(f"\nTraining rows: {len(X_train)} (80%)")
    print(f"Testing rows:  {len(X_test)} (20%)")

    # -----------------------------------------------------------------------
    # 4. Create and train the RandomForestRegressor model
    # -----------------------------------------------------------------------
    # A Random Forest builds many decision trees on slightly different views
    # of the training data and averages their predictions.
    model = RandomForestRegressor(
        n_estimators=200,         # Build 200 decision trees
        random_state=RANDOM_SEED, # Reproducible results every time
    )

    # Fit (train) ONLY on the training data — never on X_test or y_test
    model.fit(X_train, y_train)
    print("\nModel training complete: RandomForestRegressor (200 trees)")

    # -----------------------------------------------------------------------
    # 5. Evaluate the model on the unseen test set
    # -----------------------------------------------------------------------
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_test_pred)
    mse = mean_squared_error(y_test, y_test_pred)
    rmse = float(np.sqrt(mse))
    r2_test = r2_score(y_test, y_test_pred)
    r2_train = r2_score(y_train, y_train_pred)

    print("\n--- Model Evaluation (Unseen Test Set) ---")
    print(f"MAE  (Mean Absolute Error):      {mae:.2f} marks")
    print(f"MSE  (Mean Squared Error):       {mse:.2f}")
    print(f"RMSE (Root Mean Squared Error):  {rmse:.2f} marks")
    print(f"R² Score (Test Set):             {r2_test:.4f}")
    print(f"R² Score (Training Set):         {r2_train:.4f} (sanity check)")

    # Show which input features the model relied on the most
    importances = pd.Series(
        model.feature_importances_, index=FEATURE_COLUMNS
    ).sort_values(ascending=False)
    print("\n--- Feature Importance ---")
    for feature, score in importances.items():
        print(f"  {feature:35s}: {score:.4f} ({score * 100:.1f}%)")

    # -----------------------------------------------------------------------
    # 6. Save the trained model using Joblib
    # -----------------------------------------------------------------------
    # Create the `models` folder if it does not already exist
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved trained model to: {MODEL_PATH}")
    print(f"Saved file size: {MODEL_PATH.stat().st_size / 1024:.1f} KB")

    # -----------------------------------------------------------------------
    # 7. Reload the saved model and verify it works properly
    # -----------------------------------------------------------------------
    loaded_model = joblib.load(MODEL_PATH)
    loaded_test_pred = loaded_model.predict(X_test)

    # Confirm predictions from the reloaded file match the in-memory model
    assert np.allclose(y_test_pred, loaded_test_pred), (
        "Reloaded model predictions do not match the original model!"
    )
    print("Reload verification: PASSED (saved model loads and predicts identically)")

    # -----------------------------------------------------------------------
    # 8. Show Actual vs Predicted marks for 10 unseen test records
    # -----------------------------------------------------------------------
    comparison = pd.DataFrame(
        {
            "student_id": df.loc[X_test.index, "student_id"].values,
            "actual_marks": y_test.values,
            "predicted_marks": np.round(loaded_test_pred, 2),
        }
    )
    comparison["difference"] = np.round(
        comparison["predicted_marks"] - comparison["actual_marks"], 2
    )
    print("\n--- Actual vs Predicted (First 10 Test Records) ---")
    print(comparison.head(10).to_string(index=False))

    # -----------------------------------------------------------------------
    # 9. Test the reloaded model with custom sample student inputs
    # -----------------------------------------------------------------------
    # Using a DataFrame with the exact FEATURE_COLUMNS ensures column order
    # and names match what the model learned during training.
    sample_students = pd.DataFrame(
        [
            {
                "attendance_percentage": 92.0,
                "daily_study_hours": 6.0,
                "previous_semester_marks": 85.0,
                "internal_assessment_marks": 88.0,
                "assignment_completion_percentage": 95.0,
            },
            {
                "attendance_percentage": 75.0,
                "daily_study_hours": 3.5,
                "previous_semester_marks": 66.0,
                "internal_assessment_marks": 68.0,
                "assignment_completion_percentage": 74.0,
            },
            {
                "attendance_percentage": 48.0,
                "daily_study_hours": 1.0,
                "previous_semester_marks": 42.0,
                "internal_assessment_marks": 40.0,
                "assignment_completion_percentage": 45.0,
            },
        ]
    )
    sample_labels = ["High-performing sample", "Average sample", "Struggling sample"]
    sample_preds = loaded_model.predict(sample_students)

    print("\n--- Sample Student Predictions (Using Reloaded Model) ---")
    for label, pred in zip(sample_labels, sample_preds):
        print(f"  {label:24s} -> Predicted Final Exam Marks: {pred:.2f} / 100")

    print(
        "\nNOTE: These results come from a synthetic dataset created in Phase 3 "
        "and do not prove real-world prediction accuracy."
    )


if __name__ == "__main__":
    main()
