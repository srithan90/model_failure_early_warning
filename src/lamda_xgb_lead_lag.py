"""
LAMDA + XGBoost Lead-Lag Analysis

Signal at month t
        ↓
Recall at month t+1
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS = Path("results")

INPUT_FILE = RESULTS / "lamda_xgboost_monthly_monitoring.csv"
OUTPUT_FILE = RESULTS / "lamda_xgboost_lead_lag.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("Loading LAMDA XGBoost monthly monitoring...")

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["month"])

df = df.sort_values("date").reset_index(drop=True)


# ============================================================
# CREATE NEXT-MONTH RECALL
# ============================================================

df["next_date"] = df["date"].shift(-1)

df["next_recall"] = df["recall"].shift(-1)

df["expected_next_date"] = (
    df["date"] + pd.DateOffset(months=1)
)


# ============================================================
# KEEP ONLY TRUE CONSECUTIVE MONTHS
# ============================================================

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
# CALCULATE CORRELATIONS
# ============================================================

results = []


for signal_column, signal_name in signals:

    x = lead_df[signal_column]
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
            "model": "XGBoost",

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
    "LAMDA + XGBOOST LEAD-LAG RESULTS"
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