import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

MODEL_PATH = "results/frozen_model_2013_2014_2016.pkl"

YEARS = [2017, 2018, 2019, 2023, 2024]

model = joblib.load(MODEL_PATH)

print("Frozen model loaded.")
print("=" * 70)

for year in YEARS:

    test_file = f"data/{year}/{year}_test.parquet"

    df = pd.read_parquet(test_file)

    # Use exactly the features used during training
    X_test = df[model.feature_names_in_]
    y_test = df["label"]

    # Predict using the frozen model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    print(f"\nYEAR: {year}")
    print("-" * 40)
    print("Samples  :", len(X_test))
    print("Accuracy :", round(accuracy, 6))
    print("Precision:", round(precision, 6))
    print("Recall   :", round(recall, 6))
    print("F1-score :", round(f1, 6))