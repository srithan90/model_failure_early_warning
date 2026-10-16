import pandas as pd

# Load final warning scores
df = pd.read_csv("results/final_warning_score_2014.csv")

# Sort chronologically
df = df.sort_values("month").reset_index(drop=True)

# Compare this month's warning with next month's performance
df["next_month"] = df["month"].shift(-1)
df["next_f1"] = df["f1"].shift(-1)
df["next_recall"] = df["recall"].shift(-1)

# Calculate performance change
df["f1_change"] = df["next_f1"] - df["f1"]
df["recall_change"] = df["next_recall"] - df["recall"]

result = df[
    [
        "month",
        "warning_score",
        "warning_level",
        "f1",
        "next_month",
        "next_f1",
        "f1_change",
        "recall",
        "next_recall",
        "recall_change"
    ]
]

print("\nEARLY WARNING ANALYSIS")
print("=" * 100)
print(result.to_string(index=False))

# Save results
result.to_csv("results/early_warning_analysis_2014.csv", index=False)

print("\nSaved:")
print("results/early_warning_analysis_2014.csv")