from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression


# ============================================================
# CONFIGURATION
# ============================================================

DATA = Path("data")
RESULTS = Path("results")

RESULTS.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_FILE = (
    RESULTS /
    "lamda_logistic_regression.pkl"
)


TRAIN_FILES = [
    DATA / "2013" / "2013_train.parquet",
    DATA / "2014" / "2014_train.parquet",
    DATA / "2016" / "2016_train.parquet",
]


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("Loading LAMDA training data...")

frames = []

for file in TRAIN_FILES:

    print(f"Loading: {file}")

    df = pd.read_parquet(file)

    frames.append(df)


train_df = pd.concat(
    frames,
    ignore_index=True
)


# ============================================================
# SELECT FEATURES
# ============================================================

feature_columns = [
    col
    for col in train_df.columns
    if col.startswith("feat_")
]


X_train = train_df[
    feature_columns
]

y_train = train_df[
    "label"
]


print(
    f"\nTraining samples: {len(X_train)}"
)

print(
    f"Features: {len(feature_columns)}"
)

print(
    f"Benign: {(y_train == 0).sum()}"
)

print(
    f"Malware: {(y_train == 1).sum()}"
)


# ============================================================
# TRAIN LOGISTIC REGRESSION
# ============================================================

print(
    "\nTraining Logistic Regression..."
)

model = LogisticRegression(
    solver="saga",
    max_iter=100,
    random_state=42,
    n_jobs=-1
)


model.fit(
    X_train,
    y_train
)


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_FILE
)


print(
    "\nTraining completed."
)

print(
    "Model saved to:"
)

print(
    MODEL_FILE
)