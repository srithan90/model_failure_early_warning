import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from pathlib import Path

# -----------------------------
# 1. Load frozen model
# -----------------------------

model_path = Path("results/frozen_model_2013_2014_2016.pkl")
model = joblib.load(model_path)

print("Frozen model loaded successfully.")

# -----------------------------
# 2. Years to evaluate
# -----------------------------

years = [2017, 2018, 2019, 2023, 2024]

results = []

# -----------------------------
# 3. Evaluate each year
# -----------------------------

for year in years:

    print(f"\n{'=' * 40}")
    print(f"EVALUATING {year}")
    print(f"{'=' * 40}")

    test_path = Path(f"data/{year}/{year}_test.parquet")

    test_df = pd.read_parquet(test_path)

    print("Test data:", test_df.shape)

    feature_columns = [
        col for col in test_df.columns
        if col.startswith("feat_")
    ]

    X_test = test_df[feature_columns]
    y_test = test_df["label"]

    print("Running predictions...")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n{year} RESULTS")
    print("-------------------------")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    results.append({
        "year": year,
        "samples": len(test_df),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

# -----------------------------
# 4. Save results
# -----------------------------

results_df = pd.DataFrame(results)

Path("results").mkdir(exist_ok=True)

results_df.to_csv(
    "results/later_year_performance.csv",
    index=False
)

print("\n\nFINAL PERFORMANCE SUMMARY")
print("============================")
print(results_df.to_string(index=False))

print("\nSaved:")
print("results/later_year_performance.csv")