import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

# Load data
reference = pd.read_parquet("data/2013/2013_train.parquet")
deployment = pd.read_parquet("data/2014/2014_test.parquet")

print("2013 reference data:", reference.shape)
print("2014 deployment data:", deployment.shape)

# Get feature columns
feature_columns = [col for col in reference.columns if col.startswith("feat_")]

# Use a representative subset of features
np.random.seed(42)
selected_features = np.random.choice(
    feature_columns,
    size=100,
    replace=False
)

print("Features used for drift analysis:", len(selected_features))

results = []

# Calculate drift month by month
for month, group in deployment.groupby("year_month"):

    ks_values = []
    significant_features = 0

    for feature in selected_features:

        reference_values = reference[feature].values
        deployment_values = group[feature].values

        statistic, p_value = ks_2samp(
            reference_values,
            deployment_values
        )

        ks_values.append(statistic)

        if p_value < 0.05:
            significant_features += 1

    results.append({
        "month": month,
        "samples": len(group),
        "mean_ks": np.mean(ks_values),
        "median_ks": np.median(ks_values),
        "max_ks": np.max(ks_values),
        "significant_features_pct": (
            significant_features / len(selected_features)
        ) * 100
    })

results_df = pd.DataFrame(results)

print("\nMONTHLY 2014 FEATURE DRIFT")
print("--------------------------")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "results/monthly_feature_drift_2014.csv",
    index=False
)

print("\nResults saved to:")
print("results/monthly_feature_drift_2014.csv")