import os
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "results/final_health_score_monthly.csv"

OUTPUT_FILE = "results/lead_signal_analysis.csv"

os.makedirs("results", exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LEADING-SIGNAL ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date").reset_index(drop=True)

print("\nRows loaded:", len(df))


# ============================================================
# SIGNALS
# ============================================================

signals = {
    "Feature Drift (KS)": "mean_ks",
    "Prediction Shift": "prediction_shift_pct",
    "Confidence": "mean_confidence",
    "Entropy": "mean_entropy",
    "Health Score": "health_score"
}


# ============================================================
# OVERALL LEAD/LAG ANALYSIS
# ============================================================

results = []

print("\n")
print("=" * 70)
print("OVERALL LEAD/LAG CORRELATIONS")
print("=" * 70)

print(
    "\nInterpretation:"
)

print(
    "Lag 0 = signal and recall from same month"
)

print(
    "Lag 1 = signal from month t vs recall from month t+1"
)

print(
    "Lag 2 = signal from month t vs recall from month t+2"
)


for signal_name, signal_column in signals.items():

    print("\n" + signal_name)

    for lag in [0, 1, 2]:

        # Signal at month t
        signal_values = df[signal_column]

        # Recall at month t + lag
        future_recall = df["recall"].shift(-lag)

        valid = pd.concat(
            [
                signal_values,
                future_recall
            ],
            axis=1
        ).dropna()

        if (
            len(valid) < 3
            or valid.iloc[:, 0].nunique() <= 1
            or valid.iloc[:, 1].nunique() <= 1
        ):
            correlation = np.nan

        else:
            correlation = (
                valid.iloc[:, 0]
                .corr(valid.iloc[:, 1])
            )

        results.append(
            {
                "signal": signal_name,
                "signal_column": signal_column,
                "lag_months": lag,
                "correlation_with_future_recall":
                    correlation,
                "observations": len(valid)
            }
        )

        print(
            f"  Lag {lag}: "
            f"{correlation:.4f}"
        )


# ============================================================
# F1 LEAD/LAG
# ============================================================

print("\n")
print("=" * 70)
print("LEAD/LAG CORRELATIONS WITH FUTURE F1")
print("=" * 70)


for signal_name, signal_column in signals.items():

    print("\n" + signal_name)

    for lag in [0, 1, 2]:

        signal_values = df[signal_column]

        future_f1 = df["f1"].shift(-lag)

        valid = pd.concat(
            [
                signal_values,
                future_f1
            ],
            axis=1
        ).dropna()

        if (
            len(valid) < 3
            or valid.iloc[:, 0].nunique() <= 1
            or valid.iloc[:, 1].nunique() <= 1
        ):
            correlation = np.nan

        else:
            correlation = (
                valid.iloc[:, 0]
                .corr(valid.iloc[:, 1])
            )

        print(
            f"  Lag {lag}: "
            f"{correlation:.4f}"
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
# FIND STRONGEST LEADING RELATIONSHIP
# ============================================================

print("\n")
print("=" * 70)
print("LEADING-SIGNAL SUMMARY")
print("=" * 70)


for signal_name in signals.keys():

    signal_results = results_df[
        results_df["signal"] == signal_name
    ]

    lagged_results = signal_results[
        signal_results["lag_months"].isin([1, 2])
    ].copy()

    lagged_results["abs_correlation"] = (
        lagged_results[
            "correlation_with_future_recall"
        ].abs()
    )

    if len(lagged_results) == 0:
        continue

    best = lagged_results.loc[
        lagged_results["abs_correlation"].idxmax()
    ]

    print(
        f"{signal_name:25s} "
        f"best lead = {int(best['lag_months'])} month(s), "
        f"correlation = "
        f"{best['correlation_with_future_recall']:.4f}"
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 70)
print("FILE CREATED")
print("=" * 70)

print(OUTPUT_FILE)

print("\nAnalysis completed successfully.")