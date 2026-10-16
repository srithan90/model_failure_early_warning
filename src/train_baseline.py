import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
from pathlib import Path

# -----------------------------
# 1. Load combined training data
# -----------------------------

train_paths = [
    Path("data/2013/2013_train.parquet"),
    Path("data/2014/2014_train.parquet"),
    Path("data/2016/2016_train.parquet")
]

test_path = Path("data/2013/2013_test.parquet")

train_dfs = []

for path in train_paths:
    print(f"Loading: {path}")
    df = pd.read_parquet(path)
    train_dfs.append(df)

train_df = pd.concat(train_dfs, ignore_index=True)

test_df = pd.read_parquet(test_path)

print("\nCombined training data:", train_df.shape)
print("2013 test data:", test_df.shape)

# -----------------------------
# 2. Select ONLY ML features
# -----------------------------

feature_columns = [
    col for col in train_df.columns
    if col.startswith("feat_")
]

print("Number of features:", len(feature_columns))

X_train = train_df[feature_columns]
y_train = train_df["label"]

X_test = test_df[feature_columns]
y_test = test_df["label"]

# -----------------------------
# 3. Train Random Forest
# -----------------------------

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed.")

# -----------------------------
# 4. Predictions
# -----------------------------

y_pred = model.predict(X_test)

# Probability of malware
y_prob = model.predict_proba(X_test)[:, 1]

# -----------------------------
# 5. Evaluation
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n2013 TEST RESULTS")
print("-------------------------")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

# -----------------------------
# 6. Save model
# -----------------------------

Path("results").mkdir(exist_ok=True)

joblib.dump(
    model,
    "results/frozen_model_2013_2014_2016.pkl"
)

print("\nModel saved to:")
print("results/frozen_model_2013_2014_2016.pkl")