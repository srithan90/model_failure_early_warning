import pandas as pd

train = pd.read_parquet("data/2013/2013_train.parquet")
test = pd.read_parquet("data/2013/2013_test.parquet")

overlap = set(train["hash"]) & set(test["hash"])

print("Training samples:", len(train))
print("Test samples:", len(test))
print("Hash overlap:", len(overlap))