import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr


INPUT_FILE = Path(
    "results/bodmas_xgboost_monthly_monitoring.csv"
)

OUTPUT_FILE = Path(
    "results/bodmas_xgboost_lead_lag.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["month"])

df = df.sort_values("date").reset_index(drop=True)


# ============================================================
# MATCH MONTH t WITH MONTH t+1
# ============================================================

df["next_date"] = df["date"].shift(-1)

df["next_recall"] = df["recall"].shift(-1)

df["expected_next_date"] = (
    df["date"] + pd.DateOffset(months=1)
)


# Only actual consecutive months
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


# ============================================================
# CALCULATE LEAD-LAG CORRELATIONS
# ============================================================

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


results_df = pd.DataFrame(
    results
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY
# ============================================================

print("\n" + "=" * 70)

print(
    "BODMAS + XGBOOST LEAD-LAG RESULTS"
)

print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)

print(
    f"\nSaved to: {OUTPUT_FILE}"
)