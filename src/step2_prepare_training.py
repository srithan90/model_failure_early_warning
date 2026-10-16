import pandas as pd

FILES = [
    "data/2013/2013_train.parquet",
    "data/2014/2014_train.parquet",
    "data/2016/2016_train.parquet"
]

print("Loading training data...")

dataframes = []

for file in FILES:
    df = pd.read_parquet(file)

    print(file, "->", df.shape)

    # Keep only the 4561 model features
    feature_columns = [
        col for col in df.columns
        if col.startswith("feat_")
    ]

    X = df[feature_columns]
    y = df["label"]

    temp = X.copy()
    temp["label"] = y

    dataframes.append(temp)

# Combine all training years
train_df = pd.concat(dataframes, ignore_index=True)

# Separate features and target
X_train = train_df.drop(columns=["label"])
y_train = train_df["label"]

print("\nTRAINING DATA")
print("=" * 50)
print("Samples:", len(X_train))
print("Features:", X_train.shape[1])

print("\nClass distribution:")
print(y_train.value_counts())

print("\nClass proportions:")
print(y_train.value_counts(normalize=True))