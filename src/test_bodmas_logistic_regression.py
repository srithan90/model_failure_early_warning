import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


MODEL_FILE = Path(
    "results/bodmas_logistic_regression.pkl"
)

TEST_FILE = Path(
    "data/BODMAS/deployment_2020.npz"
)


print("Loading frozen BODMAS Logistic Regression...")

model = joblib.load(MODEL_FILE)

data = np.load(TEST_FILE)

X_test = data["X"]
y_test = data["y"]

print("Test samples:", X_test.shape[0])
print("Features:", X_test.shape[1])


print("\nRunning predictions...")

y_pred = model.predict(X_test)


accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    y_pred
)


print("\n" + "=" * 55)
print("BODMAS LOGISTIC REGRESSION - 2020 RESULTS")
print("=" * 55)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\nConfusion Matrix:")
print(cm)