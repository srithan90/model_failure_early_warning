import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# PATHS
# ============================================================

DATA_FILE = Path("data/BODMAS/train_2019.npz")
MODEL_FILE = Path("results/bodmas_random_forest.pkl")


# ============================================================
# LOAD TRAINING DATA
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
# TRAIN RANDOM FOREST
# ============================================================

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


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