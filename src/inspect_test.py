import pandas as pd
from pathlib import Path

file_path = Path("data/2013/2013_test.parquet")

df = pd.read_parquet(file_path)

print("Shape:", df.shape)

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nYear-month distribution:")
print(df["year_month"].value_counts().sort_index())

print("\nDuplicate hashes:")
print(df["hash"].duplicated().sum())

print("\nMissing values:")
print(df.isnull().sum().sum())