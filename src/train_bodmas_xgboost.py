import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBClassifier


DATA_FILE = Path(
    "data/BODMAS/train_2019.npz"
)

MODEL_FILE = Path(
    "results/bodmas_xgboost.pkl"
)


print("Loading BODMAS 2019 training data...")

data = np.load(DATA_FILE)

X_train = data["X"]
y_train = data["y"]

print("Training samples:", X_train.shape[0])
print("Features:", X_train.shape[1])
print("Benign:", np.sum(y_train == 0))
print("Malware:", np.sum(y_train == 1))


print("\nTraining XGBoost...")


model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
    tree_method="hist",
)


model.fit(
    X_train,
    y_train
)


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