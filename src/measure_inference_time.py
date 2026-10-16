import time
import joblib
import pandas as pd

MODEL_PATH = "results/frozen_model_2013_2014_2016.pkl"
TEST_FILE = "data/2024/2024_test.parquet"

# Load model
model = joblib.load(MODEL_PATH)

# Load test data
df = pd.read_parquet(TEST_FILE)

# Select exactly the features used during training
X = df[model.feature_names_in_]

# Use first 1000 applications
X_sample = X.iloc[:1000]

# Measure prediction time
start = time.perf_counter()

predictions = model.predict(X_sample)

end = time.perf_counter()

total_time = end - start
average_time_ms = (total_time / len(X_sample)) * 1000

print("=" * 50)
print("INFERENCE TIME")
print("=" * 50)

print("Features used:", X.shape[1])
print("Applications tested:", len(X_sample))
print("Total prediction time:", total_time, "seconds")
print("Average time per application:", average_time_ms, "ms")
print("Predictions generated:", len(predictions))