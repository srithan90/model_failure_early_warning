import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

FILES = [
    "data/2013/2013_train.parquet",
    "data/2014/2014_train.parquet",
    "data/2016/2016_train.parquet"
]

print("Loading training data...")

dataframes = []

for file in FILES:
    df = pd.read_parquet(file)

    feature_columns = [
        col for col in df.columns
        if col.startswith("feat_")
    ]

    X = df[feature_columns]
    y = df["label"]

    temp = X.copy()
    temp["label"] = y

    dataframes.append(temp)

train_df = pd.concat(dataframes, ignore_index=True)

X_train = train_df.drop(columns=["label"])
y_train = train_df["label"]

print("\nTraining Random Forest...")
print("Samples:", len(X_train))
print("Features:", X_train.shape[1])

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("\nTraining completed.")

os.makedirs("results", exist_ok=True)

MODEL_PATH = "results/frozen_model_2013_2014_2016.pkl"

joblib.dump(model, MODEL_PATH)

print("Model saved:", MODEL_PATH)