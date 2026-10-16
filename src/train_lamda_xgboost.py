from pathlib import Path
import joblib
import pandas as pd
from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILES = [
    Path("data/2013/2013_train.parquet"),
    Path("data/2014/2014_train.parquet"),
    Path("data/2016/2016_train.parquet"),
]

MODEL_FILE = Path(
    "results/lamda_xgboost.pkl"
)


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("Loading LAMDA training data...")

frames = []

for file in DATA_FILES:

    print(f"Loading: {file}")

    df = pd.read_parquet(file)

    feature_columns = [
        col for col in df.columns
        if col.startswith("feat_")
    ]

    X = df[feature_columns]
    y = df["label"]

    frames.append(
        pd.concat(
            [X, y],
            axis=1
        )
    )


data = pd.concat(
    frames,
    ignore_index=True
)


feature_columns = [
    col for col in data.columns
    if col.startswith("feat_")
]


X_train = data[feature_columns]
y_train = data["label"]


# ============================================================
# DATASET INFORMATION
# ============================================================

print()
print(f"Training samples: {len(X_train)}")
print(f"Features: {len(feature_columns)}")

print(
    f"Benign: {(y_train == 0).sum()}"
)

print(
    f"Malware: {(y_train == 1).sum()}"
)


# ============================================================
# TRAIN XGBOOST
# ============================================================

print()
print("Training XGBoost...")


model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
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

MODEL_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)


joblib.dump(
    model,
    MODEL_FILE
)


# ============================================================
# DONE
# ============================================================

print()
print("Training completed.")
print("Model saved to:")
print(MODEL_FILE)