import pandas as pd
from scipy.stats import spearmanr, pearsonr

INPUT = "results/multi_year_health_signals.csv"
OUTPUT = "results/paper_signal_comparison.csv"

df = pd.read_csv(INPUT)

signals = {
    "Confidence": "mean_confidence",
    "Entropy": "mean_entropy",
    "Feature Drift": "mean_ks",
    "Prediction Shift": "prediction_shift_pct"
}

results = []

for name, column in signals.items():

    valid = df[[column, "recall", "f1"]].dropna()

    pearson_recall, p_pearson_recall = pearsonr(
        valid[column], valid["recall"]
    )

    spearman_recall, p_spearman_recall = spearmanr(
        valid[column], valid["recall"]
    )

    pearson_f1, p_pearson_f1 = pearsonr(
        valid[column], valid["f1"]
    )

    spearman_f1, p_spearman_f1 = spearmanr(
        valid[column], valid["f1"]
    )

    results.append({
        "Signal": name,
        "Pearson_vs_Recall": pearson_recall,
        "Pearson_p_Recall": p_pearson_recall,
        "Spearman_vs_Recall": spearman_recall,
        "Spearman_p_Recall": p_spearman_recall,
        "Pearson_vs_F1": pearson_f1,
        "Pearson_p_F1": p_pearson_f1,
        "Spearman_vs_F1": spearman_f1,
        "Spearman_p_F1": p_spearman_f1,
        "Observations": len(valid)
    })

result_df = pd.DataFrame(results)

result_df.to_csv(OUTPUT, index=False)

print("\nSIGNAL COMPARISON")
print("=" * 80)
print(result_df.to_string(index=False))
print("\nSaved:", OUTPUT)