import pandas as pd
from pathlib import Path

file_path = Path("data/2013/2013_train.parquet")

df = pd.read_parquet(file_path)

print("Shape:", df.shape)

print("\nFirst 20 columns:")
print(df.columns[:20].tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes.head(15))

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nYear-month distribution:")
print(df["year_month"].value_counts().sort_index())

print("\nTotal missing values:")
print(df.isnull().sum().sum())