import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

MODEL_PATH = "results/frozen_model_2013_2014_2016.pkl"
TEST_FILE = "data/2016/2016_test.parquet"

# Load frozen model
model = joblib.load(MODEL_PATH)

print("Frozen model loaded.")
print("Features expected:", len(model.feature_names_in_))

# Load test data
df = pd.read_parquet(TEST_FILE)

# Use exactly the features used during training
X_test = df[model.feature_names_in_]
y_test = df["label"]

# Predict
predictions = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)

print("\n2016 FROZEN MODEL PERFORMANCE")
print("=" * 50)
print("Samples:", len(X_test))
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1-score :", f1)