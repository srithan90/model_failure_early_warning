from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_FILE = Path(
    "results/lamda_lightgbm.pkl"
)

TEST_FILE = Path(
    "data/2016/2016_test.parquet"
)


# ============================================================
# LOAD MODEL
# ============================================================

print(
    "Loading frozen LAMDA LightGBM..."
)

model = joblib.load(
    MODEL_FILE
)


# ============================================================
# LOAD TEST DATA
# ============================================================

print(
    "Loading LAMDA 2016 test data..."
)

df = pd.read_parquet(
    TEST_FILE
)


# ============================================================
# SELECT FEATURES
# ============================================================

feature_columns = [
    col
    for col in df.columns
    if col.startswith("feat_")
]


X_test = df[feature_columns]

y_test = df["label"]


print(
    f"Test samples: {len(X_test)}"
)

print(
    f"Features: {len(feature_columns)}"
)


# ============================================================
# PREDICTIONS
# ============================================================

print(
    "\nRunning predictions..."
)


y_pred = model.predict(
    X_test
)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)


cm = confusion_matrix(
    y_test,
    y_pred
)


# ============================================================
# DISPLAY
# ============================================================

print(
    "\n" + "=" * 60
)

print(
    "LAMDA LIGHTGBM - 2016 RESULTS"
)

print(
    "=" * 60
)

print(
    f"Accuracy:  {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall:    {recall:.4f}"
)

print(
    f"F1-score:  {f1:.4f}"
)


print(
    "\nConfusion Matrix:"
)

print(cm)