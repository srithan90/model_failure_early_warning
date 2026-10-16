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
# 2. Load 2016 test data
# -----------------------------

test_path = Path("data/2016/2016_test.parquet")
test_df = pd.read_parquet(test_path)

print("2016 test data:", test_df.shape)

# -----------------------------
# 3. Select ML features
# -----------------------------

feature_columns = [
    col for col in test_df.columns
    if col.startswith("feat_")
]

X_test = test_df[feature_columns]
y_test = test_df["label"]

# -----------------------------
# 4. Predictions
# -----------------------------

print("\nRunning predictions...")

y_pred = model.predict(X_test)

# -----------------------------
# 5. Overall performance
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\n2016 REFERENCE PERFORMANCE")
print("-----------------------------")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

# -----------------------------
# 6. Class distribution
# -----------------------------

print("\n2016 CLASS DISTRIBUTION")
print("-----------------------------")
print(y_test.value_counts())
print(
    (y_test.value_counts(normalize=True) * 100)
    .round(2)
)

# -----------------------------
# 7. Monthly performance
# -----------------------------

test_df["_prediction"] = y_pred

monthly_results = []

for month in sorted(test_df["year_month"].astype(str).unique()):

    month_df = test_df[
        test_df["year_month"].astype(str) == month
    ]

    y_true_month = month_df["label"]
    y_pred_month = month_df["_prediction"]

    monthly_results.append({
        "month": month,
        "samples": len(month_df),
        "positive_samples": int(y_true_month.sum()),
        "accuracy": accuracy_score(
            y_true_month,
            y_pred_month
        ),
        "precision": precision_score(
            y_true_month,
            y_pred_month,
            zero_division=0
        ),
        "recall": recall_score(
            y_true_month,
            y_pred_month,
            zero_division=0
        ),
        "f1": f1_score(
            y_true_month,
            y_pred_month,
            zero_division=0
        )
    })

monthly_df = pd.DataFrame(monthly_results)

print("\n2016 MONTHLY PERFORMANCE")
print("-----------------------------")
print(monthly_df.to_string(index=False))

# -----------------------------
# 8. Save results
# -----------------------------

Path("results").mkdir(exist_ok=True)

monthly_df.to_csv(
    "results/reference_performance_2016.csv",
    index=False
)

print("\nSaved:")
print("results/reference_performance_2016.csv")