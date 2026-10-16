from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS = Path("results")

MODEL_FILES = {
    "Random Forest":
        RESULTS / "bodmas_random_forest_monthly_monitoring.csv",

    "Logistic Regression":
        RESULTS / "bodmas_logistic_regression_monthly_monitoring.csv",

    "XGBoost":
        RESULTS / "bodmas_xgboost_monthly_monitoring.csv",

    "LightGBM":
        RESULTS / "bodmas_lightgbm_monthly_monitoring.csv",
}


OUTPUT_FILE = (
    RESULTS / "bodmas_4model_lead_lag.csv"
)


# ============================================================
# SIGNALS
# ============================================================

SIGNALS = [
    ("mean_confidence", "Confidence"),
    ("mean_entropy", "Entropy"),
    ("mean_ks", "Feature Drift"),
    ("prediction_shift_pct", "Prediction Shift"),
]


# ============================================================
# STORAGE
# ============================================================

all_results = []


# ============================================================
# PROCESS EACH MODEL
# ============================================================

for model_name, file_path in MODEL_FILES.items():

    print("\n" + "=" * 70)

    print(
        f"Processing {model_name}"
    )

    print("=" * 70)


    # --------------------------------------------------------
    # Load monthly monitoring data
    # --------------------------------------------------------

    if not file_path.exists():

        raise FileNotFoundError(
            f"Missing file: {file_path}"
        )


    df = pd.read_csv(
        file_path
    )


    # --------------------------------------------------------
    # Convert dates
    # --------------------------------------------------------

    df["date"] = pd.to_datetime(
        df["month"]
    )


    df = (
        df
        .sort_values("date")
        .reset_index(drop=True)
    )


    # --------------------------------------------------------
    # Create next-month information
    # --------------------------------------------------------

    df["next_date"] = (
        df["date"].shift(-1)
    )

    df["expected_next_date"] = (
        df["date"]
        + pd.DateOffset(months=1)
    )

    df["next_recall"] = (
        df["recall"].shift(-1)
    )


    # --------------------------------------------------------
    # Keep only actual consecutive months
    # --------------------------------------------------------

    lead_df = df[
        df["next_date"]
        == df["expected_next_date"]
    ].copy()


    print(
        f"Consecutive month pairs: "
        f"{len(lead_df)}"
    )


    # --------------------------------------------------------
    # Calculate lead-lag correlations
    # --------------------------------------------------------

    for signal_column, signal_name in SIGNALS:

        valid = lead_df.dropna(
            subset=[
                signal_column,
                "next_recall"
            ]
        )


        if len(valid) < 3:

            print(
                f"{signal_name}: "
                "not enough observations"
            )

            continue


        x = valid[
            signal_column
        ]

        y = valid[
            "next_recall"
        ]


        # Pearson
        pearson_r, pearson_p = pearsonr(
            x,
            y
        )


        # Spearman
        spearman_r, spearman_p = spearmanr(
            x,
            y
        )


        all_results.append(
            {
                "model":
                    model_name,

                "signal":
                    signal_name,

                "pearson_r":
                    pearson_r,

                "pearson_p":
                    pearson_p,

                "spearman_r":
                    spearman_r,

                "spearman_p":
                    spearman_p,

                "observations":
                    len(valid),
            }
        )


        print(
            f"{signal_name:20s} "
            f"Pearson={pearson_r:+.4f} "
            f"(p={pearson_p:.4f}) | "
            f"Spearman={spearman_r:+.4f} "
            f"(p={spearman_p:.4f})"
        )


# ============================================================
# CREATE FINAL DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    all_results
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
    "4-MODEL BODMAS LEAD-LAG RESULTS"
)

print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


print("\nSaved to:")

print(
    OUTPUT_FILE
)