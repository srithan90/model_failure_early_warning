"""
LAMDA + LightGBM Lead-Lag Analysis

Tests whether model-health signals at month t
are associated with Recall at month t+1.

Signals:
1. Confidence
2. Entropy
3. Feature Drift
4. Prediction Shift
"""

from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr, spearmanr


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS = Path("results")

INPUT_FILE = RESULTS / "lamda_lightgbm_monthly_monitoring.csv"

OUTPUT_FILE = RESULTS / "lamda_lightgbm_lead_lag.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("Loading LAMDA LightGBM monthly monitoring...")

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["month"])

df = df.sort_values("date").reset_index(drop=True)


# ============================================================
# CREATE NEXT-MONTH RECALL
# ============================================================

df["next_date"] = df["date"].shift(-1)

df["next_recall"] = df["recall"].shift(-1)


# Expected next calendar month
df["expected_next_date"] = (
    df["date"] + pd.DateOffset(months=1)
)


# Keep only truly consecutive months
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
# SIGNALS
# ============================================================

signals = [

    (
        "mean_confidence",
        "Confidence"
    ),

    (
        "mean_entropy",
        "Entropy"
    ),

    (
        "mean_ks",
        "Feature Drift"
    ),

    (
        "prediction_shift_pct",
        "Prediction Shift"
    ),

]


# ============================================================
# LEAD-LAG ANALYSIS
# ============================================================

results = []


for signal_column, signal_name in signals:

    x = lead_df[signal_column]

    y = lead_df["next_recall"]


    # Pearson correlation
    pearson_r, pearson_p = pearsonr(
        x,
        y
    )


    # Spearman correlation
    spearman_r, spearman_p = spearmanr(
        x,
        y
    )


    results.append(
        {
            "model": "LightGBM",
            "signal": signal_name,

            "pearson_r": pearson_r,
            "pearson_p": pearson_p,

            "spearman_r": spearman_r,
            "spearman_p": spearman_p,

            "observations": len(lead_df),
        }
    )


    print(
        f"{signal_name:<20}"
        f"Pearson={pearson_r:+.4f} "
        f"(p={pearson_p:.4f}) | "
        f"Spearman={spearman_r:+.4f} "
        f"(p={spearman_p:.4f})"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY
# ============================================================

print("\n" + "=" * 70)

print(
    "LAMDA + LIGHTGBM LEAD-LAG RESULTS"
)

print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)

print(
    f"\nSaved to:\n{OUTPUT_FILE}"
)