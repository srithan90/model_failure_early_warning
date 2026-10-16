import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

INPUT_FILE = Path("results/final_health_score_monthly.csv")
MODEL_FILE = Path("results/warning_predictor_rf.pkl")

# Load data
df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Next-month recall
df["next_recall"] = df["recall"].shift(-1)

# Future deterioration = recall drops by >= 10 percentage points
df["future_recall_drop"] = (
    (df["recall"] - df["next_recall"]) >= 0.10
).astype(int)

df = df.dropna(subset=["next_recall"])

# Observable health signals
features = [
    "mean_confidence",
    "mean_entropy",
    "mean_ks",
    "prediction_shift_pct",
]

# Chronological split
train = df[df["year"].isin([2017, 2018, 2019])].copy()
test = df[df["year"].isin([2023, 2024])].copy()

X_train = train[features]
y_train = train["future_recall_drop"]

X_test = test[features]
y_test = test["future_recall_drop"]

# Fill missing values
imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# Random Forest warning model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    max_depth=3,
    min_samples_leaf=2,
    n_jobs=-1,
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("=" * 60)
print("RANDOM FOREST WARNING PREDICTOR")
print("=" * 60)

print("\nTraining distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting distribution:")
print(y_test.value_counts().sort_index())

print("\nTEST RESULTS")
print("-" * 40)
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

# Feature importance
print("\nFeature Importance:")
for feature, importance in zip(features, model.feature_importances_):
    print(f"{feature:25s}: {importance:.4f}")

# Save model + imputer
joblib.dump(
    {
        "model": model,
        "imputer": imputer,
        "features": features,
    },
    MODEL_FILE
)

print("\nModel saved to:")
print(MODEL_FILE)