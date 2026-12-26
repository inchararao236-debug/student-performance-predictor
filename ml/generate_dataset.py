"""
Phase 3: Synthetic Student Performance Dataset Generator
--------------------------------------------------------
This script creates a realistic, synthetic dataset of student academic records
and saves it to `data/student_performance.csv`.

No real student data or personal information (names, emails, phone numbers)
is used. Every run produces the exact same dataset because a fixed random
seed is set.
"""

from pathlib import Path
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Configuration constants
# ---------------------------------------------------------------------------
RANDOM_SEED = 42          # Fixed seed so the dataset is 100% reproducible
NUM_STUDENTS = 600        # At least 500 student records are required

# Find the main project folder (one level above the `ml` folder)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_CSV = DATA_DIR / "student_performance.csv"

REQUIRED_COLUMNS = [
    "student_id",
    "attendance_percentage",
    "daily_study_hours",
    "previous_semester_marks",
    "internal_assessment_marks",
    "assignment_completion_percentage",
    "final_exam_marks",
]


def generate_student_dataset(
    num_students: int = NUM_STUDENTS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a realistic synthetic dataset of student performance records."""

    # Create a random number generator with a fixed seed.
    # Using the same seed always produces the exact same random numbers.
    rng = np.random.default_rng(seed)

    # Create anonymous student IDs: STU0001, STU0002, ..., STU0600
    student_ids = [f"STU{i:04d}" for i in range(1, num_students + 1)]

    # -----------------------------------------------------------------------
    # 2. Simulate an underlying "academic consistency" factor
    # -----------------------------------------------------------------------
    # In real classrooms, students who attend regularly often also complete
    # more assignments and score better on internal assessments.
    # A normal distribution centered at 0 with standard deviation 1 gives a
    # realistic mix of struggling, average, and high-performing students.
    consistency = rng.normal(loc=0.0, scale=1.0, size=num_students)

    # -----------------------------------------------------------------------
    # 3. Generate realistic input features and clip them to valid ranges
    # -----------------------------------------------------------------------
    # np.clip(values, min_val, max_val) ensures no impossible values occur.

    # Attendance (%): average around 78%, kept between 0 and 100
    attendance_percentage = (
        78.0 + 10.0 * consistency + rng.normal(0.0, 9.0, num_students)
    )
    attendance_percentage = np.clip(attendance_percentage, 0.0, 100.0)

    # Daily study hours: average around 4.2 hours, kept between 0 and 12
    daily_study_hours = (
        4.2 + 1.4 * consistency + rng.normal(0.0, 1.3, num_students)
    )
    daily_study_hours = np.clip(daily_study_hours, 0.0, 12.0)

    # Previous semester marks: average around 68, kept between 0 and 100
    previous_semester_marks = (
        68.0 + 11.0 * consistency + rng.normal(0.0, 9.0, num_students)
    )
    previous_semester_marks = np.clip(previous_semester_marks, 0.0, 100.0)

    # Internal assessment marks: influenced by consistency + prior marks
    internal_assessment_marks = (
        0.55 * previous_semester_marks
        + 0.45 * (70.0 + 11.0 * consistency)
        + rng.normal(0.0, 7.0, num_students)
    )
    internal_assessment_marks = np.clip(internal_assessment_marks, 0.0, 100.0)

    # Assignment completion (%): average around 76%, kept between 0 and 100
    assignment_completion_percentage = (
        76.0 + 11.0 * consistency + rng.normal(0.0, 10.0, num_students)
    )
    assignment_completion_percentage = np.clip(
        assignment_completion_percentage, 0.0, 100.0
    )

    # -----------------------------------------------------------------------
    # 4. Generate target column: final_exam_marks
    # -----------------------------------------------------------------------
    # Combine the input features using sensible weights so that higher
    # marks, attendance, assignments, and study hours generally lead to
    # better final exam scores.
    #
    # Study hours is scaled from 0–12 hours to a 0–100 scale using:
    #   (daily_study_hours / 12.0) * 100
    study_score = (daily_study_hours / 12.0) * 100.0

    # Small random noise simulates real-world exam variation (e.g., exam
    # difficulty, stress, health, or lucky/unlucky questions).
    realistic_noise = rng.normal(loc=0.0, scale=4.5, size=num_students)

    final_exam_marks = (
        0.30 * internal_assessment_marks
        + 0.25 * previous_semester_marks
        + 0.15 * attendance_percentage
        + 0.15 * study_score
        + 0.10 * assignment_completion_percentage
        + 9.0  # Small baseline offset so scores center around a realistic ~68
        + realistic_noise
    )
    final_exam_marks = np.clip(final_exam_marks, 0.0, 100.0)

    # -----------------------------------------------------------------------
    # 5. Build a Pandas DataFrame with clean, rounded values
    # -----------------------------------------------------------------------
    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "attendance_percentage": np.round(attendance_percentage, 1),
            "daily_study_hours": np.round(daily_study_hours, 2),
            "previous_semester_marks": np.round(previous_semester_marks, 1),
            "internal_assessment_marks": np.round(internal_assessment_marks, 1),
            "assignment_completion_percentage": np.round(
                assignment_completion_percentage, 1
            ),
            "final_exam_marks": np.round(final_exam_marks, 1),
        }
    )

    return df


def verify_dataset(csv_path: Path) -> pd.DataFrame:
    """Reload the saved CSV and verify all Phase 3 quality checks."""

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    # Check 1: Minimum row count
    assert len(df) >= 500, f"Expected at least 500 rows, found {len(df)}."

    # Check 2: Required columns exist
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    assert not missing_cols, f"Missing required columns: {missing_cols}"

    # Check 3: No missing (NaN/null) values
    total_nulls = int(df.isna().sum().sum())
    assert total_nulls == 0, f"Found {total_nulls} missing values."

    # Check 4: No duplicate student IDs or duplicate records
    dup_ids = int(df["student_id"].duplicated().sum())
    assert dup_ids == 0, f"Found {dup_ids} duplicate student IDs."

    feature_cols = [col for col in REQUIRED_COLUMNS if col != "student_id"]
    dup_rows = int(df.duplicated(subset=feature_cols).sum())
    assert dup_rows == 0, f"Found {dup_rows} identical student feature records."

    # Check 5: All numeric values are inside their valid ranges
    ranges = {
        "attendance_percentage": (0.0, 100.0),
        "daily_study_hours": (0.0, 12.0),
        "previous_semester_marks": (0.0, 100.0),
        "internal_assessment_marks": (0.0, 100.0),
        "assignment_completion_percentage": (0.0, 100.0),
        "final_exam_marks": (0.0, 100.0),
    }
    for col, (low, high) in ranges.items():
        actual_min = df[col].min()
        actual_max = df[col].max()
        assert actual_min >= low and actual_max <= high, (
            f"Column '{col}' out of range [{low}, {high}]: "
            f"found min={actual_min}, max={actual_max}."
        )

    return df


def main() -> None:
    """Create the `data` folder, generate the CSV, verify it, and print info."""

    # Create the `data` folder if it does not already exist
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Generate the synthetic dataset
    df_generated = generate_student_dataset(
        num_students=NUM_STUDENTS,
        seed=RANDOM_SEED,
    )

    # Save to CSV without adding an extra unnamed index column
    df_generated.to_csv(OUTPUT_CSV, index=False)
    print(f"Dataset saved successfully to: {OUTPUT_CSV}")

    # Reload and verify the saved CSV file
    df = verify_dataset(OUTPUT_CSV)

    print("\n--- Verification Summary ---")
    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Columns: {list(df.columns)}")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Duplicate rows (all features): {int(df.duplicated(subset=df.columns[1:]).sum())}")
    print("All range checks: PASSED")

    print("\n--- First 5 Rows ---")
    print(df.head().to_string(index=False))

    print("\n--- Basic Statistical Summary ---")
    print(df.describe().round(2).to_string())

    print("\n--- Correlation with final_exam_marks ---")
    numeric_df = df.drop(columns=["student_id"])
    print(
        numeric_df.corr()["final_exam_marks"]
        .sort_values(ascending=False)
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
