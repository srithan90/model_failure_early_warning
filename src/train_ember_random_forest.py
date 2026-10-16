import os
import time
import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------------------------
# Paths
# --------------------------------------------------

DATA_DIR = "data/EMBER/working"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# --------------------------------------------------
# Load reference data
# --------------------------------------------------

print("Loading EMBER reference data...")

X_train = np.load(
    os.path.join(DATA_DIR, "X_reference.npy")
)

y_train = np.load(
    os.path.join(DATA_DIR, "y_reference.npy")
)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)


# --------------------------------------------------
# Train Random Forest
# --------------------------------------------------

print("\nTraining Random Forest...")

start = time.time()

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

training_time = time.time() - start

print(f"Training completed in {training_time:.2f} seconds")


# --------------------------------------------------
# Save frozen model
# --------------------------------------------------

model_path = os.path.join(
    RESULTS_DIR,
    "ember_random_forest.pkl"
)

joblib.dump(model, model_path)

print("\nModel saved:")
print(model_path)


# --------------------------------------------------
# Basic reference performance
# --------------------------------------------------

pred = model.predict(X_train)

accuracy = accuracy_score(y_train, pred)
precision = precision_score(y_train, pred)
recall = recall_score(y_train, pred)
f1 = f1_score(y_train, pred)

print("\nReference Training Performance")
print("--------------------------------")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1       : {f1:.4f}")

print("\nRandom Forest training complete.")