import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr


INPUT_FILE = Path(
    "results/bodmas_logistic_regression_monthly_monitoring.csv"
)

OUTPUT_FILE = Path(
    "results/bodmas_logistic_regression_lead_lag.csv"
)


df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["month"])

df = df.sort_values("date").reset_index(drop=True)


# ------------------------------------------------------------
# Match month t with the actual next calendar month
# ------------------------------------------------------------

df["next_date"] = df["date"].shift(-1)

df["next_recall"] = df["recall"].shift(-1)

df["expected_next_date"] = (
    df["date"] + pd.DateOffset(months=1)
)


# Keep only consecutive months
lead_df = df[
    df["next_date"] == df["expected_next_date"]
].copy()


lead_df = lead_df.dropna(
    subset=[
        "mean_confidence",
        "mean_entropy",
        "mean_ks",
        "prediction_shift_pct",
        "next_recall",
    ]
)


print(
    f"Consecutive month pairs: {len(lead_df)}"
)


# ------------------------------------------------------------
# Calculate correlations
# ------------------------------------------------------------

results = []

signals = [
    ("mean_confidence", "Confidence"),
    ("mean_entropy", "Entropy"),
    ("mean_ks", "Feature Drift"),
    ("prediction_shift_pct", "Prediction Shift"),
]


for column, name in signals:

    x = lead_df[column]
    y = lead_df["next_recall"]

    pearson_r, pearson_p = pearsonr(
        x,
        y
    )

    spearman_r, spearman_p = spearmanr(
        x,
        y
    )

    results.append(
        {
            "signal": name,
            "pearson_r": pearson_r,
            "pearson_p": pearson_p,
            "spearman_r": spearman_r,
            "spearman_p": spearman_p,
            "observations": len(lead_df),
        }
    )


results_df = pd.DataFrame(results)


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n" + "=" * 70)
print("BODMAS + LOGISTIC REGRESSION LEAD-LAG RESULTS")
print("=" * 70)

print(
    results_df.to_string(index=False)
)

print(
    f"\nSaved to: {OUTPUT_FILE}"
)