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

# Calculate entropy
# Small value prevents log(0)
epsilon = 1e-10

entropy = -np.sum(
    probabilities * np.log2(probabilities + epsilon),
    axis=1
)

# Add entropy to dataframe
df["entropy"] = entropy

# Calculate monthly entropy statistics
results = []

for month, group in df.groupby("year_month"):

    results.append({
        "month": month,
        "samples": len(group),
        "mean_entropy": group["entropy"].mean(),
        "median_entropy": group["entropy"].median(),
        "high_entropy_pct": (group["entropy"] > 0.80).mean() * 100,
        "very_high_entropy_pct": (group["entropy"] > 0.95).mean() * 100
    })

results_df = pd.DataFrame(results)

print("\nMONTHLY 2014 ENTROPY")
print("--------------------")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "results/monthly_entropy_2014.csv",
    index=False
)

print("\nResults saved to:")
print("results/monthly_entropy_2014.csv")