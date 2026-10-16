import pandas as pd

# Load all signal results
performance = pd.read_csv(
    "results/monthly_performance_2014.csv"
)

confidence = pd.read_csv(
    "results/monthly_confidence_2014.csv"
)

entropy = pd.read_csv(
    "results/monthly_entropy_2014.csv"
)

feature_drift = pd.read_csv(
    "results/monthly_feature_drift_2014.csv"
)

prediction_distribution = pd.read_csv(
    "results/monthly_prediction_distribution_2014.csv"
)

# Select useful columns
performance = performance[
    ["month", "samples", "accuracy", "precision", "recall", "f1"]
]

confidence = confidence[
    ["month", "mean_confidence", "low_confidence_pct"]
]

entropy = entropy[
    ["month", "mean_entropy", "high_entropy_pct"]
]

feature_drift = feature_drift[
    ["month", "mean_ks", "significant_features_pct"]
]

prediction_distribution = prediction_distribution[
    ["month", "malware_distribution_shift_pct"]
]

# Merge everything
combined = performance.merge(
    confidence, on="month"
).merge(
    entropy, on="month"
).merge(
    feature_drift, on="month"
).merge(
    prediction_distribution, on="month"
)

print("\nCOMBINED 2014 MODEL HEALTH RESULTS")
print("-----------------------------------")
print(combined.to_string(index=False))

# Save
combined.to_csv(
    "results/combined_signals_2014.csv",
    index=False
)

print("\nResults saved to:")
print("results/combined_signals_2014.csv")