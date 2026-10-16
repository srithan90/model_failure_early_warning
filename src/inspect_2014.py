import pandas as pd

df = pd.read_parquet("data/2014/2014_test.parquet")

print("Shape:", df.shape)

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nYear-month distribution:")
print(df["year_month"].value_counts().sort_index())

print("\nDuplicate hashes:")
print(df["hash"].duplicated().sum())

print("\nMissing values:")
print(df.isnull().sum().sum())