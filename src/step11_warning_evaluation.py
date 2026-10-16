import pandas as pd
import numpy as np

INPUT = "results/step9_monthly_monitoring.csv"
OUTPUT = "results/step11_warning_evaluation.csv"

df = pd.read_csv(INPUT)

# ------------------------------------------------------------
# Create proper calendar date
# ------------------------------------------------------------

df["date"] = pd.to_datetime(
    df["year"].astype(str) + "-" +
    df["month"].astype(str).str[-2:] + "-01"
)

df = df.sort_values("date").reset_index(drop=True)

# ------------------------------------------------------------
# Create actual next-month performance
# ------------------------------------------------------------

future = df[["date", "recall", "f1"]].copy()

future["date"] = future["date"] - pd.DateOffset(months=1)

future.rename(
    columns={
        "recall": "next_recall",
        "f1": "next_f1"
    },
    inplace=True
)

df = df.merge(
    future,
    on="date",
    how="left"
)

# ------------------------------------------------------------
# Define future deterioration
# ------------------------------------------------------------

df["next_recall_drop"] = (
    df["recall"] - df["next_recall"]
)

df["future_recall_drop_10pp"] = (
    df["next_recall_drop"] >= 0.10
)

# ------------------------------------------------------------
# Calibration period
# ------------------------------------------------------------

calibration = df[
    df["year"].isin([2017, 2018, 2019])
].copy()

signals = {
    "confidence": "mean_confidence",
    "entropy": "mean_entropy",
    "feature_drift": "mean_ks",
    "prediction_shift": "prediction_shift_pct"
}

# ------------------------------------------------------------
# Calculate 75th-percentile thresholds
# ------------------------------------------------------------

thresholds = {}

for name, column in signals.items():

    thresholds[name] = calibration[column].quantile(0.75)

print("\nWARNING THRESHOLDS")
print("=" * 60)

for name, threshold in thresholds.items():
    print(name, ":", threshold)

# ------------------------------------------------------------
# Apply signal warnings
# ------------------------------------------------------------

df["confidence_warning"] = (
    df["mean_confidence"] <=
    thresholds["confidence"]
)

df["entropy_warning"] = (
    df["mean_entropy"] >=
    thresholds["entropy"]
)

df["feature_drift_warning"] = (
    df["mean_ks"] >=
    thresholds["feature_drift"]
)

df["prediction_shift_warning"] = (
    df["prediction_shift_pct"] >=
    thresholds["prediction_shift"]
)

warning_columns = [
    "confidence_warning",
    "entropy_warning",
    "feature_drift_warning",
    "prediction_shift_warning"
]

df["warning_signal_count"] = (
    df[warning_columns].sum(axis=1)
)

# At least 2 signals abnormal
df["warning"] = (
    df["warning_signal_count"] >= 2
)

# ------------------------------------------------------------
# Independent test period
# ------------------------------------------------------------

test = df[
    df["year"].isin([2023, 2024])
].copy()

events = test["future_recall_drop_10pp"]

warnings = test["warning"]

true_events = events.sum()

warnings_before_events = (
    events & warnings
).sum()

false_warnings = (
    (~events) & warnings
).sum()

event_detection_rate = (
    warnings_before_events / true_events
    if true_events > 0
    else np.nan
)

print("\nWARNING EVALUATION")
print("=" * 60)

print("Test months:", len(test))
print("Future Recall-drop events:", true_events)
print("Warnings:", warnings.sum())
print(
    "Events preceded by warning:",
    warnings_before_events
)
print(
    "Lead-time detection rate:",
    event_detection_rate * 100,
    "%"
)
print("False warnings:", false_warnings)

# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

df.to_csv(
    OUTPUT,
    index=False
)

print("\nSaved:", OUTPUT)