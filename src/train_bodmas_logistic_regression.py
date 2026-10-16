import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# ============================================================
# PATHS
# ============================================================

DATA_FILE = Path("data/BODMAS/train_2019.npz")
MODEL_FILE = Path(
    "results/bodmas_logistic_regression.pkl"
)


# ============================================================
# LOAD DATA
# ============================================================

print("Loading BODMAS 2019 training data...")

data = np.load(DATA_FILE)

X_train = data["X"]
y_train = data["y"]

print("Training samples:", X_train.shape[0])
print("Features:", X_train.shape[1])
print("Benign:", np.sum(y_train == 0))
print("Malware:", np.sum(y_train == 1))


# ============================================================
# MODEL
# ============================================================

print("\nTraining Logistic Regression...")


model = Pipeline(
    [
        (
            "scaler",
            StandardScaler(
                with_mean=False
            )
        ),
        (
            "logistic_regression",
            LogisticRegression(
                max_iter=1000,
                solver="liblinear",
                random_state=42
            )
        )
    ]
)


# ============================================================
# TRAIN
# ============================================================

model.fit(
    X_train,
    y_train
)


# ============================================================
# SAVE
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

print(
    "Model saved to:"
)

print(
    MODEL_FILE
)