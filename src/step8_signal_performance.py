import pandas as pd
from scipy.stats import pearsonr, spearmanr

SIGNALS = "results/step6_health_signals.csv"

# Performance values from Step 5
PERFORMANCE = {
    2017: {"recall": 0.594803, "f1": 0.720851},
    2018: {"recall": 0.543075, "f1": 0.683785},
    2019: {"recall": 0.817963, "f1": 0.884081},
    2023: {"recall": 0.596958, "f1": 0.735938},
    2024: {"recall": 0.471698, "f1": 0.563910}
}

df = pd.read_csv(SIGNALS)

performance_df = pd.DataFrame.from_dict(
    PERFORMANCE,
    orient="index"
).reset_index()

performance_df.rename(
    columns={"index": "year"},
    inplace=True
)

df = df.merge(
    performance_df,
    on="year"
)

signals = {
    "Confidence": "mean_confidence",
    "Entropy": "mean_entropy",
    "Feature Drift": "mean_ks",
    "Prediction Shift": "prediction_shift_pct"
}

results = []

for name, column in signals.items():

    pearson_recall, p1 = pearsonr(
        df[column],
        df["recall"]
    )

    spearman_recall, p2 = spearmanr(
        df[column],
        df["recall"]
    )

    pearson_f1, p3 = pearsonr(
        df[column],
        df["f1"]
    )

    spearman_f1, p4 = spearmanr(
        df[column],
        df["f1"]
    )

    results.append({
        "Signal": name,
        "Pearson_Recall": pearson_recall,
        "Spearman_Recall": spearman_recall,
        "Pearson_F1": pearson_f1,
        "Spearman_F1": spearman_f1
    })

result_df = pd.DataFrame(results)

print("\nSIGNAL vs MODEL PERFORMANCE")
print("=" * 80)
print(result_df.to_string(index=False))

result_df.to_csv(
    "results/step8_signal_performance.csv",
    index=False
)

print("\nSaved: results/step8_signal_performance.csv")