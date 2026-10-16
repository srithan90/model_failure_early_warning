import pandas as pd
import numpy as np

# Load consolidated signal data
df = pd.read_csv("results/combined_signals_2014.csv")

# Healthy reference values from 2013
reference = {
    "mean_confidence": 0.9495,
    "mean_entropy": 0.1923,
    "prediction_shift": 0.0,
    "mean_ks": 0.000535
}

# Practical scales for each signal.
# These prevent one signal from dominating the score.
scales = {
    "mean_confidence": 0.05,
    "mean_entropy": 0.20,
    "prediction_shift": 10.0,
    "mean_ks": 0.01
}

# Calculate normalized warning components
# Lower confidence = worse
df["confidence_component"] = (
    (reference["mean_confidence"] - df["mean_confidence"])
    / scales["mean_confidence"]
).clip(lower=0)

# Higher entropy = worse
df["entropy_component"] = (
    (df["mean_entropy"] - reference["mean_entropy"])
    / scales["mean_entropy"]
).clip(lower=0)

# Larger prediction shift = worse
df["prediction_component"] = (
    (df["malware_distribution_shift_pct"] - reference["prediction_shift"])
    / scales["prediction_shift"]
).clip(lower=0)

# Larger feature drift = worse
df["drift_component"] = (
    (df["mean_ks"] - reference["mean_ks"])
    / scales["mean_ks"]
).clip(lower=0)

# Cap each component so one signal cannot completely dominate
df["confidence_component"] = df["confidence_component"].clip(upper=3)
df["entropy_component"] = df["entropy_component"].clip(upper=3)
df["prediction_component"] = df["prediction_component"].clip(upper=3)
df["drift_component"] = df["drift_component"].clip(upper=3)

# Combined warning score
df["warning_score"] = (
    0.30 * df["confidence_component"]
    + 0.30 * df["entropy_component"]
    + 0.20 * df["prediction_component"]
    + 0.20 * df["drift_component"]
)

# Convert score into warning levels
def classify(score):
    if score < 0.75:
        return "Healthy"
    elif score < 1.50:
        return "Warning"
    else:
        return "High Risk"

df["warning_level"] = df["warning_score"].apply(classify)

# Display important results
result = df[
    [
        "month",
        "f1",
        "recall",
        "mean_confidence",
        "mean_entropy",
        "mean_ks",
        "malware_distribution_shift_pct",
        "warning_score",
        "warning_level"
    ]
]

print("\nFINAL WARNING SCORE")
print("=" * 80)
print(result.to_string(index=False))

# Save
result.to_csv("results/final_warning_score_2014.csv", index=False)

print("\nSaved:")
print("results/final_warning_score_2014.csv")