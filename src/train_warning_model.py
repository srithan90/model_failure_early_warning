import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# --------------------------------------------------
# Files
# --------------------------------------------------

INPUT_FILE = Path("results/final_health_score_monthly.csv")
MODEL_FILE = Path("results/warning_predictor.pkl")

# --------------------------------------------------
# Load data
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date").reset_index(drop=True)

# --------------------------------------------------
# Create next-month recall
# --------------------------------------------------

df["next_recall"] = df["recall"].shift(-1)

# Target:
# 1 = next month's recall drops by >= 10 percentage points
# 0 = otherwise

df["future_recall_drop"] = (
    (df["recall"] - df["next_recall"]) >= 0.10
).astype(int)

# Last row has no next month
df = df.dropna(subset=["next_recall"])

# --------------------------------------------------
# Observable health signals
# --------------------------------------------------

features = [
    "mean_confidence",
    "mean_entropy",
    "mean_ks",
    "prediction_shift_pct",
]

X = df[features]
y = df["future_recall_drop"]

# --------------------------------------------------
# Chronological split
# --------------------------------------------------

train = df[df["year"].isin([2017, 2018, 2019])].copy()

test = df[df["year"].isin([2023, 2024])].copy()

X_train = train[features]
y_train = train["future_recall_drop"]

X_test = test[features]
y_test = test["future_recall_drop"]

print("=" * 60)
print("WARNING PREDICTOR")
print("=" * 60)

print("\nTraining years: 2017, 2018, 2019")
print("Testing years: 2023, 2024")

print("\nTraining distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting distribution:")
print(y_test.value_counts().sort_index())

# --------------------------------------------------
# Model
# --------------------------------------------------

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("scaler", StandardScaler()),

    (
        "classifier",
        LogisticRegression(
            class_weight="balanced",
            random_state=42,
            max_iter=1000
        )
    )
])

# --------------------------------------------------
# Train
# --------------------------------------------------

model.fit(X_train, y_train)

# --------------------------------------------------
# Test
# --------------------------------------------------

y_pred = model.predict(X_test)

# --------------------------------------------------
# Metrics
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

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

print("\n" + "=" * 60)
print("TEST RESULTS")
print("=" * 60)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1       : {f1:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "No Future Drop",
            "Future Recall Drop"
        ],
        zero_division=0
    )
)

# --------------------------------------------------
# Save model
# --------------------------------------------------

joblib.dump(model, MODEL_FILE)

print("\nModel saved to:")
print(MODEL_FILE)