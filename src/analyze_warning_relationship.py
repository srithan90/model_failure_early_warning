import pandas as pd
from scipy.stats import pearsonr, spearmanr

# Load early-warning results
df = pd.read_csv("results/early_warning_analysis_2014.csv")

# Remove the final month because it has no next-month result
df = df.dropna(subset=["f1_change", "recall_change"])

# Correlation between warning score and next-month performance change
pearson_f1, p_f1 = pearsonr(
    df["warning_score"],
    df["f1_change"]
)

spearman_f1, sp_p_f1 = spearmanr(
    df["warning_score"],
    df["f1_change"]
)

pearson_recall, p_recall = pearsonr(
    df["warning_score"],
    df["recall_change"]
)

spearman_recall, sp_p_recall = spearmanr(
    df["warning_score"],
    df["recall_change"]
)

print("\nWARNING → NEXT-MONTH PERFORMANCE RELATIONSHIP")
print("=" * 65)

print(f"\nF1:")
print(f"Pearson correlation  : {pearson_f1:.4f}")
print(f"Pearson p-value      : {p_f1:.4f}")
print(f"Spearman correlation : {spearman_f1:.4f}")
print(f"Spearman p-value     : {sp_p_f1:.4f}")

print(f"\nRecall:")
print(f"Pearson correlation  : {pearson_recall:.4f}")
print(f"Pearson p-value      : {p_recall:.4f}")
print(f"Spearman correlation : {spearman_recall:.4f}")
print(f"Spearman p-value     : {sp_p_recall:.4f}")

print("\nInterpretation:")
print("Negative correlation means higher warning scores tend to")
print("be followed by decreases in performance.")

# Save
output = pd.DataFrame({
    "metric": [
        "F1 Pearson",
        "F1 Spearman",
        "Recall Pearson",
        "Recall Spearman"
    ],
    "correlation": [
        pearson_f1,
        spearman_f1,
        pearson_recall,
        spearman_recall
    ]
})

output.to_csv(
    "results/warning_relationship_statistics.csv",
    index=False
)

print("\nSaved:")
print("results/warning_relationship_statistics.csv")