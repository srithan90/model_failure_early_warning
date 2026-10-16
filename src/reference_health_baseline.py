import pandas as pd
import joblib
import numpy as np
from scipy.stats import ks_2samp

# --------------------------------------------------
# LOAD MODEL AND REFERENCE DATA
# --------------------------------------------------

model = joblib.load("results/baseline_model_2013.pkl")

reference = pd.read_parquet(
    "data/2013/2013_test.parquet"
)

print("Frozen 2013 model loaded.")
print("2013 reference data:", reference.shape)

feature_columns = [
    col for col in reference.columns
    if col.startswith("feat_")
]

X = reference[feature_columns]

# --------------------------------------------------
# PREDICTION PROBABILITIES
# --------------------------------------------------

probabilities = model.predict_proba(X)

# Confidence
confidence = np.max(probabilities, axis=1)

# Entropy
epsilon = 1e-10

entropy = -np.sum(
    probabilities * np.log2(probabilities + epsilon),
    axis=1
)

# Predictions
predictions = model.predict(X)

# Prediction distribution
malware_prediction_pct = (
    (predictions == 1).mean() * 100
)

# --------------------------------------------------
# FEATURE DRIFT REFERENCE
# --------------------------------------------------

np.random.seed(42)

selected_features = np.random.choice(
    feature_columns,
    size=100,
    replace=False
)

# Split the 2013 reference data into two halves.
# This estimates the normal amount of drift caused
# simply by sampling variability.

half = len(reference) // 2

reference_a = reference.iloc[:half]
reference_b = reference.iloc[half:]

ks_values = []
significant_features = 0

for feature in selected_features:

    statistic, p_value = ks_2samp(
        reference_a[feature].values,
        reference_b[feature].values
    )

    ks_values.append(statistic)

    if p_value < 0.05:
        significant_features += 1

mean_ks = np.mean(ks_values)
significant_features_pct = (
    significant_features /
    len(selected_features)
) * 100

# --------------------------------------------------
# PRINT HEALTH BASELINE
# --------------------------------------------------

print("\n2013 HEALTHY REFERENCE BASELINE")
print("--------------------------------")

print(f"Mean confidence       : {confidence.mean():.4f}")
print(f"Median confidence     : {np.median(confidence):.4f}")
print(
    f"Low confidence <0.70 : "
    f"{(confidence < 0.70).mean() * 100:.2f}%"
)

print(f"\nMean entropy          : {entropy.mean():.4f}")
print(f"Median entropy        : {np.median(entropy):.4f}")
print(
    f"High entropy >0.80   : "
    f"{(entropy > 0.80).mean() * 100:.2f}%"
)

print(
    f"\nPredicted malware     : "
    f"{malware_prediction_pct:.2f}%"
)

print(f"\nMean KS               : {mean_ks:.6f}")
print(
    f"Significant features  : "
    f"{significant_features_pct:.2f}%"
)

# --------------------------------------------------
# SAVE BASELINE
# --------------------------------------------------

baseline = {
    "mean_confidence": confidence.mean(),
    "median_confidence": np.median(confidence),
    "low_confidence_pct": (
        confidence < 0.70
    ).mean() * 100,

    "mean_entropy": entropy.mean(),
    "median_entropy": np.median(entropy),
    "high_entropy_pct": (
        entropy > 0.80
    ).mean() * 100,

    "predicted_malware_pct":
        malware_prediction_pct,

    "mean_ks": mean_ks,

    "significant_features_pct":
        significant_features_pct
}

baseline_df = pd.DataFrame([baseline])

baseline_df.to_csv(
    "results/reference_health_baseline.csv",
    index=False
)

print("\nBaseline saved to:")
print("results/reference_health_baseline.csv")