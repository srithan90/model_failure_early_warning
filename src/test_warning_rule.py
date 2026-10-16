import pandas as pd
from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = "results/development_signals.csv"

OUTPUT_FILE = "results/development_warning_results.csv"


# ============================================================
# 2016 REFERENCE VALUES
# ============================================================

REFERENCE_CONFIDENCE = 0.9287

REFERENCE_ENTROPY = 0.2491

REFERENCE_PREDICTED_MALWARE = 39.60


# ============================================================
# WARNING THRESHOLDS
# ============================================================

CONFIDENCE_THRESHOLD = (
    REFERENCE_CONFIDENCE * 0.90
)

ENTROPY_THRESHOLD = (
    REFERENCE_ENTROPY * 1.50
)

PREDICTION_SHIFT_THRESHOLD = 20.0

KS_THRESHOLD = 0.0200


# ============================================================
# DEGRADATION DEFINITION
# ============================================================

REFERENCE_RECALL = 0.9259

DEGRADATION_THRESHOLD = (
    REFERENCE_RECALL - 0.10
)

MINIMUM_POSITIVE_SAMPLES = 30


# ============================================================
# LOAD DEVELOPMENT SIGNALS
# ============================================================

print("Loading development signals...")

df = pd.read_csv(
    INPUT_FILE
)

print(
    f"Loaded {len(df)} monthly observations."
)


# ============================================================
# CREATE PROPER DATE COLUMN
# ============================================================

df["date"] = pd.to_datetime(
    df["month"].astype(str)
)


# Sort chronologically

df = df.sort_values(
    ["year", "date"]
).reset_index(drop=True)


# ============================================================
# CALCULATE ABNORMAL SIGNALS
# ============================================================


# ------------------------------------------------------------
# 1. LOW CONFIDENCE
# ------------------------------------------------------------

df["low_confidence_signal"] = (
    df["mean_confidence"]
    < CONFIDENCE_THRESHOLD
)


# ------------------------------------------------------------
# 2. HIGH ENTROPY
# ------------------------------------------------------------

df["high_entropy_signal"] = (
    df["mean_entropy"]
    > ENTROPY_THRESHOLD
)


# ------------------------------------------------------------
# 3. PREDICTION DISTRIBUTION SHIFT
# ------------------------------------------------------------

df["prediction_shift_signal"] = (
    df["prediction_distribution_shift"]
    >= PREDICTION_SHIFT_THRESHOLD
)


# ------------------------------------------------------------
# 4. FEATURE DRIFT
# ------------------------------------------------------------

df["feature_drift_signal"] = (
    df["mean_ks"]
    >= KS_THRESHOLD
)


# ============================================================
# COUNT ABNORMAL SIGNALS
# ============================================================

signal_columns = [

    "low_confidence_signal",

    "high_entropy_signal",

    "prediction_shift_signal",

    "feature_drift_signal"
]


df["abnormal_signal_count"] = (
    df[signal_columns]
    .sum(axis=1)
)


# ============================================================
# RAW WARNING LEVEL
# ============================================================

def determine_warning(count):

    if count >= 3:

        return "Possible Model Failure"

    elif count == 2:

        return "Warning"

    else:

        return "Healthy"


df["raw_warning"] = (
    df["abnormal_signal_count"]
    .apply(determine_warning)
)


# ============================================================
# PERSISTENCE RULE
# ============================================================

# A warning requires abnormal signals in two
# ACTUALLY CONSECUTIVE calendar months.
#
# Example:
#
# 2017-03 -> 2017-04
# counts as consecutive.
#
# 2017-05 -> 2017-09
# does NOT count as consecutive.


df["persistent_warning"] = "No"


for i in range(1, len(df)):

    current_date = df.loc[
        i,
        "date"
    ]

    previous_date = df.loc[
        i - 1,
        "date"
    ]

    current_warning = (
        df.loc[
            i,
            "abnormal_signal_count"
        ] >= 2
    )

    previous_warning = (
        df.loc[
            i - 1,
            "abnormal_signal_count"
        ] >= 2
    )


    # Difference between months

    month_difference = (
        (current_date.year - previous_date.year)
        * 12
        +
        (current_date.month - previous_date.month)
    )


    # Must be exactly one month apart

    if (
        current_warning
        and previous_warning
        and month_difference == 1
    ):

        df.loc[
            i,
            "persistent_warning"
        ] = "Yes"


# ============================================================
# ACTUAL DEGRADATION
# ============================================================

df["actual_degradation"] = (

    (df["positive_samples"]
     >= MINIMUM_POSITIVE_SAMPLES)

    &

    (df["recall"]
     < DEGRADATION_THRESHOLD)
)


# ============================================================
# PRINT THRESHOLDS
# ============================================================

print("\n")
print("=" * 60)
print("WARNING RULE")
print("=" * 60)

print(
    f"Confidence threshold: "
    f"{CONFIDENCE_THRESHOLD:.4f}"
)

print(
    f"Entropy threshold: "
    f"{ENTROPY_THRESHOLD:.4f}"
)

print(
    f"Prediction shift threshold: "
    f"{PREDICTION_SHIFT_THRESHOLD:.2f} "
    f"percentage points"
)

print(
    f"Feature KS threshold: "
    f"{KS_THRESHOLD:.4f}"
)

print(
    f"Degradation recall threshold: "
    f"{DEGRADATION_THRESHOLD:.4f}"
)

print(
    f"Minimum positive samples: "
    f"{MINIMUM_POSITIVE_SAMPLES}"
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

display_columns = [

    "year",

    "month",

    "positive_samples",

    "recall",

    "f1",

    "low_confidence_signal",

    "high_entropy_signal",

    "prediction_shift_signal",

    "feature_drift_signal",

    "abnormal_signal_count",

    "raw_warning",

    "persistent_warning",

    "actual_degradation"
]


print("\n")
print("=" * 60)
print("DEVELOPMENT WARNING RESULTS")
print("=" * 60)

print(
    df[
        display_columns
    ].to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

Path("results").mkdir(
    exist_ok=True
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

persistent_count = (
    df["persistent_warning"] == "Yes"
).sum()

degradation_count = (
    df["actual_degradation"]
).sum()


print("\n")
print("=" * 60)
print("SUMMARY")
print("=" * 60)

print(
    f"Persistent warning months: "
    f"{persistent_count}"
)

print(
    f"Actual degradation months: "
    f"{degradation_count}"
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n")
print("=" * 60)
print("RESULTS SAVED")
print("=" * 60)

print(
    OUTPUT_FILE
)