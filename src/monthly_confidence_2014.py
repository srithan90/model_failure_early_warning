import pandas as pd
import joblib
import numpy as np

# Load frozen 2013 model
model = joblib.load("results/baseline_model_2013.pkl")

print("Frozen 2013 model loaded.")

# Load 2014 data
df = pd.read_parquet("data/2014/2014_test.parquet")

feature_columns = [col for col in df.columns if col.startswith("feat_")]
X = df[feature_columns]

print("2014 data:", df.shape)

# Get prediction probabilities
probabilities = model.predict_proba(X)

# Confidence = probability of the predicted class
confidence = np.max(probabilities, axis=1)

# Add confidence to dataframe
df["confidence"] = confidence

# Calculate monthly confidence statistics
results = []

for month, group in df.groupby("year_month"):

    results.append({
        "month": month,
        "samples": len(group),
        "mean_confidence": group["confidence"].mean(),
        "median_confidence": group["confidence"].median(),
        "low_confidence_pct": (group["confidence"] < 0.70).mean() * 100,
        "very_low_confidence_pct": (group["confidence"] < 0.60).mean() * 100
    })

results_df = pd.DataFrame(results)

print("\nMONTHLY 2014 CONFIDENCE")
print("-----------------------")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "results/monthly_confidence_2014.csv",
    index=False
)

print("\nResults saved to:")
print("results/monthly_confidence_2014.csv")