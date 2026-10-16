from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILES = [
    Path("data/2013/2013_train.parquet"),
    Path("data/2014/2014_train.parquet"),
    Path("data/2016/2016_train.parquet"),
]

MODEL_FILE = Path(
    "results/lamda_lightgbm.pkl"
)


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("Loading LAMDA training data...")

dataframes = []

for file in DATA_FILES:

    print(f"Loading: {file}")

    df = pd.read_parquet(file)

    dataframes.append(df)


combined = pd.concat(
    dataframes,
    ignore_index=True
)


# ============================================================
# SELECT FEATURES
# ============================================================

feature_columns = [
    col
    for col in combined.columns
    if col.startswith("feat_")
]


X = combined[feature_columns]

y = combined["label"]


print(
    f"\nTraining samples: {len(X)}"
)

print(
    f"Features: {len(feature_columns)}"
)

print(
    f"Benign: {(y == 0).sum()}"
)

print(
    f"Malware: {(y == 1).sum()}"
)


# ============================================================
# TRAIN LIGHTGBM
# ============================================================

print("\nTraining LightGBM...")


model = LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)


model.fit(
    X,
    y
)


# ============================================================
# SAVE MODEL
# ============================================================

MODEL_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)


joblib.dump(
    model,
    MODEL_FILE
)


print("\nTraining completed.")

print("Model saved to:")

print(MODEL_FILE)