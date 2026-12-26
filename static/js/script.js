/* ==========================================================================
   Student Performance Predictor - Phase 7 Frontend JavaScript
   Handles:
   1. Client-side input validation (required, numeric, and min/max ranges)
   2. Quick-fill sample profiles for easy testing
   3. Sending POST /predict requests with fetch() and Content-Type: application/json
   4. Loading indicator and duplicate-submission protection
   5. Rendering actual predictions, progress bar, category badge, and API errors
   ========================================================================== */

// ---------------------------------------------------------------------------
// 1. Validation rules (matches the backend rules in app.py)
// ---------------------------------------------------------------------------
const FIELD_RULES = {
  attendance_percentage: {
    label: "Attendance Percentage",
    min: 0,
    max: 100,
    unit: "%",
  },
  daily_study_hours: {
    label: "Daily Study Hours",
    min: 0,
    max: 12,
    unit: " hrs",
  },
  previous_semester_marks: {
    label: "Previous Semester Marks",
    min: 0,
    max: 100,
    unit: " / 100",
  },
  internal_assessment_marks: {
    label: "Internal Assessment Marks",
    min: 0,
    max: 100,
    unit: " / 100",
  },
  assignment_completion_percentage: {
    label: "Assignment Completion Percentage",
    min: 0,
    max: 100,
    unit: "%",
  },
};

const FIELD_NAMES = Object.keys(FIELD_RULES);

// Sample student profiles for the quick-fill buttons
const SAMPLE_PROFILES = {
  high: {
    attendance_percentage: 92,
    daily_study_hours: 6,
    previous_semester_marks: 85,
    internal_assessment_marks: 88,
    assignment_completion_percentage: 95,
  },
  average: {
    attendance_percentage: 75,
    daily_study_hours: 3.5,
    previous_semester_marks: 66,
    internal_assessment_marks: 68,
    assignment_completion_percentage: 74,
  },
  struggling: {
    attendance_percentage: 48,
    daily_study_hours: 1,
    previous_semester_marks: 42,
    internal_assessment_marks: 40,
    assignment_completion_percentage: 45,
  },
};

// ---------------------------------------------------------------------------
// 2. Grab references to HTML elements
// ---------------------------------------------------------------------------
const form = document.getElementById("prediction-form");
const predictBtn = document.getElementById("predict-btn");
const predictBtnText = predictBtn.querySelector("span");
const resetBtn = document.getElementById("reset-btn");
const formAlert = document.getElementById("form-alert");
const formAlertTitle = document.getElementById("form-alert-title");
const formAlertText = document.getElementById("form-alert-text");

const resultPlaceholder = document.getElementById("result-placeholder");
const resultLoading = document.getElementById("result-loading");
const resultContent = document.getElementById("result-content");

const predictedMarksEl = document.getElementById("predicted-marks");
const progressBarEl = document.getElementById("score-progress-bar");
const categoryBadgeEl = document.getElementById("performance-category");
const resultNoteEl = document.getElementById("result-note");

// Prediction History DOM references (Phase 8 SQLite integration)
const refreshHistoryBtn = document.getElementById("refresh-history-btn");
const historyCountEl = document.getElementById("history-count");
const historyErrorEl = document.getElementById("history-error");
const historyErrorTextEl = document.getElementById("history-error-text");
const historyEmptyEl = document.getElementById("history-empty");
const historyTableWrapperEl = document.getElementById("history-table-wrapper");
const historyTableBodyEl = document.getElementById("history-table-body");

// Guard flag to prevent sending duplicate requests while one is in flight
let isSubmitting = false;

// ---------------------------------------------------------------------------
// 3. UI State Helpers
// ---------------------------------------------------------------------------
function showResultState(state) {
  // Hide all three panels first, then reveal only the active one
  resultPlaceholder.classList.add("hidden");
  resultLoading.classList.add("hidden");
  resultContent.classList.add("hidden");

  if (state === "placeholder") {
    resultPlaceholder.classList.remove("hidden");
  } else if (state === "loading") {
    resultLoading.classList.remove("hidden");
  } else if (state === "result") {
    resultContent.classList.remove("hidden");
  }
}

function setFormAlert(message, title = "Please fix the highlighted fields") {
  if (!message) {
    formAlert.classList.add("hidden");
    return;
  }
  formAlertTitle.textContent = title;
  formAlertText.textContent = message;
  formAlert.classList.remove("hidden");
}

function setSubmittingState(submitting) {
  isSubmitting = submitting;
  predictBtn.disabled = submitting;
  resetBtn.disabled = submitting;
  if (predictBtnText) {
    predictBtnText.textContent = submitting ? "Predicting..." : "Predict Performance";
  }
}

function setFieldVisualState(fieldName, errorMessage) {
  const group = document.querySelector(`.form-group[data-field="${fieldName}"]`);
  const errorEl = document.getElementById(`error-${fieldName}`);

  if (!group || !errorEl) return;

  if (errorMessage) {
    group.classList.add("has-error");
    group.classList.remove("is-valid");
    errorEl.textContent = errorMessage;
  } else {
    group.classList.remove("has-error");
    group.classList.add("is-valid");
    errorEl.textContent = "";
  }
}

function clearFieldState(fieldName) {
  const group = document.querySelector(`.form-group[data-field="${fieldName}"]`);
  const errorEl = document.getElementById(`error-${fieldName}`);

  if (!group || !errorEl) return;

  group.classList.remove("has-error", "is-valid");
  errorEl.textContent = "";
}

// ---------------------------------------------------------------------------
// 4. Validation Logic
// ---------------------------------------------------------------------------
function validateSingleField(fieldName) {
  const rule = FIELD_RULES[fieldName];
  const input = document.getElementById(fieldName);
  const rawValue = input.value.trim();

  // Check if empty
  if (rawValue === "") {
    return {
      valid: false,
      error: `${rule.label} is required.`,
      value: null,
    };
  }

  // Convert text to number and reject invalid text / NaN / Infinity
  const numericValue = Number(rawValue);
  if (!Number.isFinite(numericValue)) {
    return {
      valid: false,
      error: `Please enter a valid number for ${rule.label}.`,
      value: null,
    };
  }

  // Check valid numeric range
  if (numericValue < rule.min || numericValue > rule.max) {
    return {
      valid: false,
      error: `${rule.label} must be between ${rule.min} and ${rule.max}.`,
      value: null,
    };
  }

  return {
    valid: true,
    error: "",
    value: numericValue,
  };
}

function validateAllFields() {
  const cleanedValues = {};
  let errorCount = 0;

  for (const fieldName of FIELD_NAMES) {
    const result = validateSingleField(fieldName);
    setFieldVisualState(fieldName, result.error);

    if (!result.valid) {
      errorCount += 1;
    } else {
      cleanedValues[fieldName] = result.value;
    }
  }

  return {
    isValid: errorCount === 0,
    errorCount,
    values: cleanedValues,
  };
}

// ---------------------------------------------------------------------------
// 5. Render Helpers (ready to display real API responses in Phase 7)
// ---------------------------------------------------------------------------
function updateInputSummary(values) {
  for (const fieldName of FIELD_NAMES) {
    const rule = FIELD_RULES[fieldName];
    const targetEl = document.getElementById(`summary-${fieldName}`);
    if (targetEl) {
      targetEl.textContent = `${values[fieldName]}${rule.unit}`;
    }
  }
}

function applyCategoryBadgeStyle(categoryText) {
  categoryBadgeEl.className = "category-badge";

  if (categoryText === "Excellent") {
    categoryBadgeEl.classList.add("badge-excellent");
    progressBarEl.style.backgroundColor = "var(--excellent-bar)";
  } else if (categoryText === "Good") {
    categoryBadgeEl.classList.add("badge-good");
    progressBarEl.style.backgroundColor = "var(--good-bar)";
  } else if (categoryText === "Average") {
    categoryBadgeEl.classList.add("badge-average");
    progressBarEl.style.backgroundColor = "var(--average-bar)";
  } else if (categoryText === "Needs Improvement") {
    categoryBadgeEl.classList.add("badge-needs");
    progressBarEl.style.backgroundColor = "var(--needs-bar)";
  } else {
    categoryBadgeEl.classList.add("badge-pending");
    progressBarEl.style.backgroundColor = "var(--primary)";
  }

  categoryBadgeEl.textContent = categoryText;
}

/**
 * Display the real prediction returned by Flask's POST /predict endpoint.
 */
function renderResult(values, apiResponse) {
  const score = Number(apiResponse.predicted_final_exam_marks);
  const clampedScore = Math.max(0, Math.min(100, score));

  updateInputSummary(apiResponse.input || values);
  predictedMarksEl.textContent = clampedScore.toFixed(2);
  progressBarEl.style.width = `${clampedScore}%`;
  applyCategoryBadgeStyle(apiResponse.performance_category);
  resultNoteEl.textContent =
    apiResponse.note || "Prediction is based on a model trained on synthetic data.";

  showResultState("result");
}

/**
 * Extract a clear error message from a Flask JSON error response.
 */
function extractApiErrorMessage(data, status) {
  if (data && Array.isArray(data.details) && data.details.length > 0) {
    return data.details.join(" ");
  }
  if (data && data.message) {
    return data.message;
  }
  if (data && data.error) {
    return data.error;
  }
  return `Server returned an unexpected error (HTTP ${status}).`;
}

// ---------------------------------------------------------------------------
// 6. Event Listeners
// ---------------------------------------------------------------------------

// Live validation as the user types or leaves a field
for (const fieldName of FIELD_NAMES) {
  const input = document.getElementById(fieldName);
  input.addEventListener("blur", () => {
    const result = validateSingleField(fieldName);
    setFieldVisualState(fieldName, result.error);
  });

  input.addEventListener("input", () => {
    const group = document.querySelector(`.form-group[data-field="${fieldName}"]`);
    if (group.classList.contains("has-error")) {
      const result = validateSingleField(fieldName);
      setFieldVisualState(fieldName, result.error);
    }
  });
}

// Quick-fill sample buttons
document.querySelectorAll(".chip-btn").forEach((button) => {
  button.addEventListener("click", () => {
    const key = button.dataset.sample;
    const profile = SAMPLE_PROFILES[key];
    if (!profile) return;

    for (const fieldName of FIELD_NAMES) {
      document.getElementById(fieldName).value = profile[fieldName];
      setFieldVisualState(fieldName, "");
    }
    setFormAlert("");
  });
});

// Reset button clears the form, validation states, and result panel
resetBtn.addEventListener("click", () => {
  form.reset();
  setFormAlert("");
  FIELD_NAMES.forEach(clearFieldState);
  showResultState("placeholder");
});

// Form submit handler (sends live POST request to Flask /predict API)
form.addEventListener("submit", async (event) => {
  event.preventDefault(); // Stop the browser from reloading the page

  // Prevent duplicate requests if a prediction is already running
  if (isSubmitting) {
    return;
  }

  const validation = validateAllFields();

  if (!validation.isValid) {
    const word = validation.errorCount === 1 ? "field" : "fields";
    setFormAlert(
      `${validation.errorCount} ${word} need attention. Please enter valid numbers within each allowed range.`,
      "Please fix the highlighted fields"
    );
    showResultState("placeholder");
    return;
  }

  // Clear old errors, lock buttons, and show loading spinner
  setFormAlert("");
  setSubmittingState(true);
  showResultState("loading");

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(validation.values),
    });

    // Try parsing the response body as JSON (Flask returns JSON for errors too)
    let data = null;
    try {
      data = await response.json();
    } catch (_parseError) {
      data = null;
    }

    // Handle HTTP error responses (400 validation errors, 500 server errors, etc.)
    if (!response.ok) {
      const errorMessage = extractApiErrorMessage(data, response.status);
      setFormAlert(errorMessage, "Prediction request failed");
      showResultState("placeholder");
      return;
    }

    // Confirm the expected prediction fields are present before rendering
    if (
      !data ||
      typeof data.predicted_final_exam_marks !== "number" ||
      typeof data.performance_category !== "string"
    ) {
      setFormAlert(
        "The server returned an unexpected response format. Please try again.",
        "Prediction error"
      );
      showResultState("placeholder");
      return;
    }

    // Render the real ML prediction, progress bar, badge, and input summary
    renderResult(validation.values, data);

    // Reload the SQLite prediction history table so the new record appears right away
    loadPredictionHistory();
  } catch (_networkError) {
    // Runs when Flask is stopped, unreachable, or the network drops
    setFormAlert(
      "Could not connect to the Flask server. Make sure app.py is running and try again.",
      "Server unavailable"
    );
    showResultState("placeholder");
  } finally {
    // Always re-enable the buttons when the request finishes or fails
    setSubmittingState(false);
  }
});

// ---------------------------------------------------------------------------
// 7. Prediction History (Phase 8 - SQLite via GET /api/history)
// ---------------------------------------------------------------------------
function getCategoryBadgeClass(categoryText) {
  if (categoryText === "Excellent") return "badge-excellent";
  if (categoryText === "Good") return "badge-good";
  if (categoryText === "Average") return "badge-average";
  if (categoryText === "Needs Improvement") return "badge-needs";
  return "badge-pending";
}

function renderHistoryRows(records) {
  historyTableBodyEl.innerHTML = "";

  if (!Array.isArray(records) || records.length === 0) {
    historyCountEl.textContent = "0 saved predictions";
    historyTableWrapperEl.classList.add("hidden");
    historyEmptyEl.classList.remove("hidden");
    return;
  }

  const label = records.length === 1 ? "saved prediction" : "saved predictions";
  historyCountEl.textContent = `${records.length} ${label} (newest first)`;
  historyEmptyEl.classList.add("hidden");

  for (const record of records) {
    const tr = document.createElement("tr");

    // 1. Prediction ID
    const idTd = document.createElement("td");
    idTd.className = "history-id";
    idTd.textContent = `#${record.id}`;
    tr.appendChild(idTd);

    // 2. Attendance
    const attendanceTd = document.createElement("td");
    attendanceTd.textContent = `${Number(record.attendance_percentage)}%`;
    tr.appendChild(attendanceTd);

    // 3. Daily study hours
    const hoursTd = document.createElement("td");
    hoursTd.textContent = `${Number(record.daily_study_hours)} hrs`;
    tr.appendChild(hoursTd);

    // 4. Predicted final exam marks
    const marksTd = document.createElement("td");
    marksTd.className = "history-marks";
    marksTd.textContent = `${Number(record.predicted_final_marks).toFixed(2)} / 100`;
    tr.appendChild(marksTd);

    // 5. Performance category badge
    const categoryTd = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = `category-badge ${getCategoryBadgeClass(record.performance_category)}`;
    badge.textContent = record.performance_category;
    categoryTd.appendChild(badge);
    tr.appendChild(categoryTd);

    // 6. Date and time
    const dateTd = document.createElement("td");
    dateTd.className = "history-date";
    dateTd.textContent = record.created_at;
    tr.appendChild(dateTd);

    historyTableBodyEl.appendChild(tr);
  }

  historyTableWrapperEl.classList.remove("hidden");
}

async function loadPredictionHistory() {
  refreshHistoryBtn.disabled = true;
  historyErrorEl.classList.add("hidden");

  try {
    const response = await fetch("/api/history", { method: "GET" });
    let data = null;
    try {
      data = await response.json();
    } catch (_parseError) {
      data = null;
    }

    if (!response.ok || !data || !Array.isArray(data.predictions)) {
      const msg = extractApiErrorMessage(data, response.status);
      historyErrorTextEl.textContent = msg;
      historyErrorEl.classList.remove("hidden");
      return;
    }

    renderHistoryRows(data.predictions);
  } catch (_networkError) {
    historyErrorTextEl.textContent =
      "Could not connect to the Flask server to load prediction history.";
    historyErrorEl.classList.remove("hidden");
  } finally {
    refreshHistoryBtn.disabled = false;
  }
}

refreshHistoryBtn.addEventListener("click", loadPredictionHistory);

// Load existing prediction history automatically when the page opens
document.addEventListener("DOMContentLoaded", loadPredictionHistory);
