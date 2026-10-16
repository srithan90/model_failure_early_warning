import pandas as pd
import joblib

# Load frozen 2013 model
model = joblib.load("results/baseline_model_2013.pkl")

print("Frozen 2013 model loaded.")

# Load 2013 test data as the reference distribution
reference = pd.read_parquet("data/2013/2013_test.parquet")

# Load 2014 deployment data
deployment = pd.read_parquet("data/2014/2014_test.parquet")

feature_columns = [col for col in reference.columns if col.startswith("feat_")]

print("2013 reference data:", reference.shape)
print("2014 deployment data:", deployment.shape)

# --------------------------------------------------
# 2013 REFERENCE PREDICTION DISTRIBUTION
# --------------------------------------------------

X_reference = reference[feature_columns]

reference_predictions = model.predict(X_reference)

reference_malware_pct = (reference_predictions == 1).mean() * 100
reference_benign_pct = (reference_predictions == 0).mean() * 100

print("\n2013 REFERENCE PREDICTION DISTRIBUTION")
print("---------------------------------------")
print(f"Benign : {reference_benign_pct:.2f}%")
print(f"Malware: {reference_malware_pct:.2f}%")

# --------------------------------------------------
# 2014 MONTHLY PREDICTION DISTRIBUTION
# --------------------------------------------------

X_deployment = deployment[feature_columns]

deployment["prediction"] = model.predict(X_deployment)

results = []

for month, group in deployment.groupby("year_month"):

    malware_pct = (group["prediction"] == 1).mean() * 100
    benign_pct = (group["prediction"] == 0).mean() * 100

    # Absolute change in malware prediction percentage
    distribution_shift = abs(
        malware_pct - reference_malware_pct
    )

    results.append({
        "month": month,
        "samples": len(group),
        "predicted_benign_pct": benign_pct,
        "predicted_malware_pct": malware_pct,
        "malware_distribution_shift_pct": distribution_shift
    })

results_df = pd.DataFrame(results)

print("\nMONTHLY 2014 PREDICTION DISTRIBUTION")
print("------------------------------------")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "results/monthly_prediction_distribution_2014.csv",
    index=False
)

print("\nResults saved to:")
print("results/monthly_prediction_distribution_2014.csv")