from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr, spearmanr


RESULTS = Path("results")

INPUT_FILE = RESULTS / "lamda_logistic_regression_monthly_monitoring.csv"
OUTPUT_FILE = RESULTS / "lamda_logistic_regression_lead_lag.csv"


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

df["month"] = pd.to_datetime(df["month"])

df = df.sort_values("month").reset_index(drop=True)


# ------------------------------------------------------------
# CREATE NEXT-MONTH RECALL
# ------------------------------------------------------------

df["next_recall"] = df["recall"].shift(-1)

df = df.dropna(subset=["next_recall"]).copy()


# ------------------------------------------------------------
# SIGNALS
# ------------------------------------------------------------

signals = {
    "Confidence": "mean_confidence",
    "Entropy": "mean_entropy",
    "Feature Drift": "mean_ks",
    "Prediction Shift": "prediction_shift_pct",
}


results = []


# ------------------------------------------------------------
# LEAD-LAG ANALYSIS
# ------------------------------------------------------------

for signal_name, column in signals.items():

    x = df[column]
    y = df["next_recall"]

    pearson_r, pearson_p = pearsonr(x, y)
    spearman_r, spearman_p = spearmanr(x, y)

    results.append({
        "model": "Logistic Regression",
        "signal": signal_name,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
        "observations": len(df),
    })


# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ------------------------------------------------------------
# DISPLAY
# ------------------------------------------------------------

print("=" * 70)
print("LAMDA LOGISTIC REGRESSION LEAD-LAG ANALYSIS")
print("=" * 70)

print()

print(result_df.to_string(index=False))

print()

print("Saved to:")
print(OUTPUT_FILE)