import os
import pandas as pd
from scipy.stats import pearsonr, spearmanr

INPUT_FILE = "results/ember_4model_monthly_monitoring.csv"
OUTPUT_FILE = "results/ember_4model_lead_lag.csv"

df = pd.read_csv(INPUT_FILE)

df["month"] = pd.to_datetime(df["month"])

signals = {
    "Confidence": "mean_confidence",
    "Entropy": "mean_entropy",
    "Feature Drift": "mean_ks",
    "Prediction Shift": "prediction_shift_pct"
}

results = []

for model, group in df.groupby("model"):

    group = group.sort_values("month").reset_index(drop=True)

    # Signal at month t
    # Performance at month t+1
    group["next_recall"] = group["recall"].shift(-1)
    group["next_f1"] = group["f1"].shift(-1)

    print("\n" + "=" * 70)
    print(model.upper())
    print("=" * 70)

    for signal_name, signal_col in signals.items():

        data = group[[signal_col, "next_recall", "next_f1"]].dropna()

        if len(data) < 3:
            continue

        pearson_recall, pearson_recall_p = pearsonr(
            data[signal_col],
            data["next_recall"]
        )

        spearman_recall, spearman_recall_p = spearmanr(
            data[signal_col],
            data["next_recall"]
        )

        pearson_f1, pearson_f1_p = pearsonr(
            data[signal_col],
            data["next_f1"]
        )

        spearman_f1, spearman_f1_p = spearmanr(
            data[signal_col],
            data["next_f1"]
        )

        results.append({
            "model": model,
            "signal": signal_name,
            "n": len(data),

            "pearson_next_recall": pearson_recall,
            "pearson_recall_p": pearson_recall_p,

            "spearman_next_recall": spearman_recall,
            "spearman_recall_p": spearman_recall_p,

            "pearson_next_f1": pearson_f1,
            "pearson_f1_p": pearson_f1_p,

            "spearman_next_f1": spearman_f1,
            "spearman_f1_p": spearman_f1_p
        })

        print(
            f"{signal_name:20s} | "
            f"Pearson Recall: {pearson_recall:+.4f} "
            f"(p={pearson_recall_p:.4f}) | "
            f"Spearman Recall: {spearman_recall:+.4f} "
            f"(p={spearman_recall_p:.4f})"
        )

results_df = pd.DataFrame(results)

os.makedirs("results", exist_ok=True)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 70)
print("EMBER LEAD-LAG ANALYSIS COMPLETE")
print("=" * 70)

print("\nSaved:")
print(OUTPUT_FILE)

print("\nFull results:")
print(results_df.to_string(index=False))