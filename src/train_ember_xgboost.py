import os
import time
import joblib
import numpy as np

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

DATA_DIR = "data/EMBER/working"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

print("Loading EMBER reference data...")

X_train = np.load(os.path.join(DATA_DIR, "X_reference.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_reference.npy"))

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\nTraining XGBoost...")

start = time.time()

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

training_time = time.time() - start

print(f"Training completed in {training_time:.2f} seconds")

model_path = os.path.join(
    RESULTS_DIR,
    "ember_xgboost.pkl"
)

joblib.dump(model, model_path)

print("\nModel saved:")
print(model_path)

pred = model.predict(X_train)

print("\nReference Training Performance")
print("--------------------------------")
print(f"Accuracy : {accuracy_score(y_train, pred):.4f}")
print(f"Precision: {precision_score(y_train, pred):.4f}")
print(f"Recall   : {recall_score(y_train, pred):.4f}")
print(f"F1       : {f1_score(y_train, pred):.4f}")

print("\nXGBoost training complete.")