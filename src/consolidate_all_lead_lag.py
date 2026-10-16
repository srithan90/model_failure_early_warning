import os
import pandas as pd

RESULTS_DIR = "results"

files = {
    "LAMDA": "lamda_4model_lead_lag_summary.csv",
    "BODMAS": "bodmas_4model_lead_lag.csv",
    "EMBER": "ember_4model_lead_lag.csv"
}

all_results = []

for dataset, filename in files.items():

    path = os.path.join(RESULTS_DIR, filename)

    if not os.path.exists(path):
        print(f"WARNING: Missing {path}")
        continue

    df = pd.read_csv(path)

    df.insert(0, "dataset", dataset)

    all_results.append(df)


combined = pd.concat(
    all_results,
    ignore_index=True
)

output = os.path.join(
    RESULTS_DIR,
    "all_datasets_4model_lead_lag.csv"
)

combined.to_csv(
    output,
    index=False
)

print("=" * 80)
print("ALL DATASETS LEAD-LAG CONSOLIDATION")
print("=" * 80)

print("\nSaved:")
print(output)

print("\nShape:")
print(combined.shape)

print("\nDatasets:")
print(combined["dataset"].value_counts())

print("\nFull results:")
print(combined.to_string(index=False))