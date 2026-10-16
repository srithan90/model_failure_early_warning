import pandas as pd
from scipy.stats import pearsonr, spearmanr

INPUT = "results/step9_monthly_monitoring.csv"
OUTPUT = "results/step10_lead_lag.csv"

df = pd.read_csv(INPUT)

# ------------------------------------------------------------
# Create a proper calendar date
# ------------------------------------------------------------

df["date"] = pd.to_datetime(
    df["year"].astype(str) + "-" +
    df["month"].astype(str).str[-2:] + "-01"
)

df = df.sort_values("date").reset_index(drop=True)

# ------------------------------------------------------------
# Create actual NEXT calendar month
# ------------------------------------------------------------

future = df[
    ["date", "recall", "f1"]
].copy()

future["date"] = future["date"] - pd.DateOffset(months=1)

future.rename(
    columns={
        "recall": "next_recall",
        "f1": "next_f1"
    },
    inplace=True
)

# Match month t with actual month t+1
merged = df.merge(
    future,
    on="date",
    how="inner"
)

signals = {
    "Confidence": "mean_confidence",
    "Entropy": "mean_entropy",
    "Feature Drift": "mean_ks",
    "Prediction Shift": "prediction_shift_pct"
}

results = []

for name, column in signals.items():

    valid = merged[
        [column, "next_recall", "next_f1"]
    ].dropna()

    pearson_recall, p_recall = pearsonr(
        valid[column],
        valid["next_recall"]
    )

    spearman_recall, sp_recall = spearmanr(
        valid[column],
        valid["next_recall"]
    )

    pearson_f1, p_f1 = pearsonr(
        valid[column],
        valid["next_f1"]
    )

    spearman_f1, sp_f1 = spearmanr(
        valid[column],
        valid["next_f1"]
    )

    results.append({
        "Signal": name,

        "Pearson_Next_Recall":
            pearson_recall,

        "Pearson_p_Next_Recall":
            p_recall,

        "Spearman_Next_Recall":
            spearman_recall,

        "Spearman_p_Next_Recall":
            sp_recall,

        "Pearson_Next_F1":
            pearson_f1,

        "Pearson_p_Next_F1":
            p_f1,

        "Spearman_Next_F1":
            spearman_f1,

        "Spearman_p_Next_F1":
            sp_f1,

        "Observations":
            len(valid)
    })


result_df = pd.DataFrame(results)

print("\nLEAD/LAG ANALYSIS")
print("=" * 100)
print("Signal at month t → actual next calendar month's performance")
print("=" * 100)

print(
    result_df.to_string(index=False)
)

result_df.to_csv(
    OUTPUT,
    index=False
)

print("\nSaved:", OUTPUT)