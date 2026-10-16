import pandas as pd
import numpy as np

# --------------------------------------------------
# LOAD RESULTS
# --------------------------------------------------

data = pd.read_csv(
    "results/combined_signals_2014.csv"
)

baseline = pd.read_csv(
    "results/reference_health_baseline.csv"
).iloc[0]

# --------------------------------------------------
# CALCULATE DEVIATION FROM HEALTHY BASELINE
# --------------------------------------------------

# Confidence:
# Lower confidence = worse health
data["confidence_deviation"] = (
    baseline["mean_confidence"] -
    data["mean_confidence"]
) / baseline["mean_confidence"]

# Entropy:
# Higher entropy = worse health
data["entropy_deviation"] = (
    data["mean_entropy"] -
    baseline["mean_entropy"]
) / baseline["mean_entropy"]

# Prediction distribution:
# Larger shift = worse health
data["prediction_shift_deviation"] = (
    data["malware_distribution_shift_pct"] / 100
)

# Feature drift:
# Larger KS = more drift
data["feature_drift_deviation"] = (
    data["mean_ks"] / 0.01
)

# --------------------------------------------------
# CLIP NEGATIVE VALUES
# --------------------------------------------------

# A signal moving in a healthy direction
# should not reduce the warning score.

for column in [
    "confidence_deviation",
    "entropy_deviation",
    "prediction_shift_deviation",
    "feature_drift_deviation"
]:

    data[column] = data[column].clip(lower=0)

# --------------------------------------------------
# NORMALIZE EACH SIGNAL
# --------------------------------------------------

# Convert each signal into a 0-1-ish contribution.
# This is a prototype score, not the final validated
# warning threshold.

data["confidence_score"] = (
    data["confidence_deviation"] /
    (data["confidence_deviation"].max() + 1e-10)
)

data["entropy_score"] = (
    data["entropy_deviation"] /
    (data["entropy_deviation"].max() + 1e-10)
)

data["prediction_shift_score"] = (
    data["prediction_shift_deviation"] /
    (data["prediction_shift_deviation"].max() + 1e-10)
)

data["feature_drift_score"] = (
    data["feature_drift_deviation"] /
    (data["feature_drift_deviation"].max() + 1e-10)
)

# --------------------------------------------------
# COMBINED SCORE
# --------------------------------------------------

data["combined_warning_score"] = (
    0.30 * data["confidence_score"] +
    0.30 * data["entropy_score"] +
    0.20 * data["prediction_shift_score"] +
    0.20 * data["feature_drift_score"]
)

# --------------------------------------------------
# DISPLAY
# --------------------------------------------------

columns_to_show = [
    "month",
    "f1",
    "confidence_score",
    "entropy_score",
    "prediction_shift_score",
    "feature_drift_score",
    "combined_warning_score"
]

print("\nCOMBINED WARNING SCORE")
print("----------------------")

print(
    data[columns_to_show]
    .to_string(index=False)
)

# --------------------------------------------------
# SAVE
# --------------------------------------------------

data.to_csv(
    "results/combined_warning_score_2014.csv",
    index=False
)

print("\nResults saved to:")
print("results/combined_warning_score_2014.csv")