from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = Path("data/BODMAS/train_2019.npz")
MODEL_FILE = Path("results/bodmas_lightgbm.pkl")


# ============================================================
# LOAD DATA
# ============================================================

print("Loading BODMAS 2019 training data...")

data = np.load(DATA_FILE)

X_train = data["X"]
y_train = data["y"]


print(f"Training samples: {X_train.shape[0]}")
print(f"Features: {X_train.shape[1]}")

print(
    f"Benign: {(y_train == 0).sum()}"
)

print(
    f"Malware: {(y_train == 1).sum()}"
)


# ============================================================
# TRAIN LIGHTGBM
# ============================================================

print("\nTraining LightGBM...")

model = LGBMClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=-1,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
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

print("\nTraining completed.")

print("Model saved to:")
print(MODEL_FILE)