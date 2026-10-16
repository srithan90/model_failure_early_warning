import pandas as pd
from scipy.stats import pearsonr, spearmanr

INPUT = "results/multi_year_health_signals.csv"
OUTPUT = "results/paper_lead_lag.csv"

df = pd.read_csv(INPUT)
df["date"] = pd.to_datetime(df["month"])

signals = {
    "Confidence": "mean_confidence",
    "Entropy": "mean_entropy",
    "Feature Drift": "mean_ks",
    "Prediction Shift": "prediction_shift_pct"
}

# Create the actual next-calendar-month date
future = df[["date", "recall", "f1"]].copy()
future["date"] = future["date"] - pd.DateOffset(months=1)

merged = df.merge(
    future,
    on="date",
    suffixes=("", "_next")
)

results = []

for name, column in signals.items():

    valid = merged[[column, "recall_next", "f1_next"]].dropna()

    pearson_recall, p_pearson_recall = pearsonr(
        valid[column], valid["recall_next"]
    )

    spearman_recall, p_spearman_recall = spearmanr(
        valid[column], valid["recall_next"]
    )

    pearson_f1, p_pearson_f1 = pearsonr(
        valid[column], valid["f1_next"]
    )

    spearman_f1, p_spearman_f1 = spearmanr(
        valid[column], valid["f1_next"]
    )

    results.append({
        "Signal": name,
        "Pearson_Next_Recall": pearson_recall,
        "Pearson_p_Next_Recall": p_pearson_recall,
        "Spearman_Next_Recall": spearman_recall,
        "Spearman_p_Next_Recall": p_spearman_recall,
        "Pearson_Next_F1": pearson_f1,
        "Pearson_p_Next_F1": p_pearson_f1,
        "Spearman_Next_F1": spearman_f1,
        "Spearman_p_Next_F1": p_spearman_f1,
        "Observations": len(valid)
    })

result_df = pd.DataFrame(results)

print("\nLEAD/LAG: SIGNAL AT MONTH t → PERFORMANCE AT MONTH t+1")
print("=" * 100)
print(result_df.to_string(index=False))

result_df.to_csv(OUTPUT, index=False)

print("\nSaved:", OUTPUT)