import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load frozen 2013 model
model = joblib.load("results/baseline_model_2013.pkl")

print("Frozen 2013 model loaded.")

# Load 2014 data
df = pd.read_parquet("data/2014/2014_test.parquet")

feature_columns = [col for col in df.columns if col.startswith("feat_")]

print("2014 data:", df.shape)

# Store monthly results
results = []

# Evaluate month by month
for month, group in df.groupby("year_month"):

    X = group[feature_columns]
    y = group["label"]

    y_pred = model.predict(X)

    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred, zero_division=0)
    recall = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)

    results.append({
        "month": month,
        "samples": len(group),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

# Create results table
results_df = pd.DataFrame(results)

print("\nMONTHLY 2014 PERFORMANCE")
print("-------------------------")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv("results/monthly_performance_2014.csv", index=False)

print("\nResults saved to:")
print("results/monthly_performance_2014.csv")