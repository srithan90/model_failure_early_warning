import pandas as pd
import numpy as np

INPUT = "results/step6_health_signals.csv"
OUTPUT = "results/step7_health_score.csv"

df = pd.read_csv(INPUT)


# ============================================================
# NORMALIZE EACH SIGNAL
# ============================================================

# Confidence:
# Lower confidence = worse
confidence_reference = 0.9287

df["confidence_risk"] = (
    (confidence_reference - df["mean_confidence"])
    / confidence_reference
).clip(lower=0)


# Entropy:
# Higher entropy = worse
entropy_reference = 0.2491

df["entropy_risk"] = (
    (df["mean_entropy"] - entropy_reference)
    / entropy_reference
).clip(lower=0)


# Feature drift:
# Higher KS = worse
df["feature_drift_risk"] = df["mean_ks"].clip(lower=0)


# Prediction shift:
# Higher shift = worse
df["prediction_shift_risk"] = (
    df["prediction_shift_pct"] / 100
).clip(lower=0)


# ============================================================
# ROBUST SCALING
# ============================================================

def robust_scale(series):

    median = series.median()

    q75 = series.quantile(0.75)
    q25 = series.quantile(0.25)

    iqr = q75 - q25

    if iqr == 0:
        return pd.Series(
            np.zeros(len(series)),
            index=series.index
        )

    return ((series - median) / iqr).clip(lower=0)


df["confidence_scaled"] = robust_scale(
    df["confidence_risk"]
)

df["entropy_scaled"] = robust_scale(
    df["entropy_risk"]
)

df["feature_drift_scaled"] = robust_scale(
    df["feature_drift_risk"]
)

df["prediction_shift_scaled"] = robust_scale(
    df["prediction_shift_risk"]
)


# ============================================================
# COMBINED HEALTH SCORE
# ============================================================

df["health_score"] = (
    df["confidence_scaled"]
    + df["entropy_scaled"]
    + df["feature_drift_scaled"]
    + df["prediction_shift_scaled"]
) / 4


# ============================================================
# CLASSIFY HEALTH
# ============================================================

q50 = df["health_score"].quantile(0.50)
q75 = df["health_score"].quantile(0.75)


def classify_health(score):

    if score <= q50:
        return "Healthy"

    elif score <= q75:
        return "Warning"

    else:
        return "Possible Model Failure"


df["health_state"] = df["health_score"].apply(
    classify_health
)


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUTPUT,
    index=False
)


print("\nHEALTH SCORE")
print("=" * 70)

print(
    df[
        [
            "year",
            "health_score",
            "health_state"
        ]
    ].to_string(index=False)
)

print("\nThresholds:")
print("Healthy / Warning:", q50)
print("Warning / Failure:", q75)

print("\nSaved:", OUTPUT)