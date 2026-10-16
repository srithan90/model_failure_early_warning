import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# -----------------------------
# 1. Load frozen model
# -----------------------------

model = joblib.load(
    "results/baseline_model_2013.pkl"
)

print("Frozen 2013 model loaded.")

# -----------------------------
# 2. Load 2014 test data
# -----------------------------

df = pd.read_parquet(
    "data/2014/2014_test.parquet"
)

# -----------------------------
# 3. Select ML features
# -----------------------------

feature_columns = [
    col for col in df.columns
    if col.startswith("feat_")
]

X = df[feature_columns]
y = df["label"]

print("2014 data:", df.shape)

# -----------------------------
# 4. Predict
# -----------------------------

y_pred = model.predict(X)

# -----------------------------
# 5. Evaluate
# -----------------------------

accuracy = accuracy_score(y, y_pred)
precision = precision_score(y, y_pred)
recall = recall_score(y, y_pred)
f1 = f1_score(y, y_pred)

print("\n2014 DEPLOYMENT RESULTS")
print("-------------------------")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")