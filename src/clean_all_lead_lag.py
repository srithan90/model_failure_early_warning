import pandas as pd

INPUT = "results/all_datasets_4model_lead_lag.csv"
OUTPUT = "results/clean_all_lead_lag.csv"

df = pd.read_csv(INPUT)

rows = []

for _, row in df.iterrows():

    # LAMDA / BODMAS
    if pd.notna(row["pearson_r"]):
        rows.append({
            "Dataset": row["dataset"],
            "Model": row["model"],
            "Signal": row["signal"],
            "Observations": int(row["observations"]),
            "Pearson r": row["pearson_r"],
            "Pearson p": row["pearson_p"],
            "Spearman r": row["spearman_r"],
            "Spearman p": row["spearman_p"]
        })

    # EMBER
    else:
        rows.append({
            "Dataset": row["dataset"],
            "Model": row["model"],
            "Signal": row["signal"],
            "Observations": int(row["n"]),
            "Pearson r": row["pearson_next_recall"],
            "Pearson p": row["pearson_recall_p"],
            "Spearman r": row["spearman_next_recall"],
            "Spearman p": row["spearman_recall_p"]
        })

clean = pd.DataFrame(rows)

clean.to_csv(OUTPUT, index=False)

print("=" * 80)
print("CLEAN LEAD-LAG RESULTS")
print("=" * 80)

print("\nSaved:")
print(OUTPUT)

print("\nShape:")
print(clean.shape)

print("\nColumns:")
print(clean.columns.tolist())

print("\nResults:")
print(clean.to_string(index=False))