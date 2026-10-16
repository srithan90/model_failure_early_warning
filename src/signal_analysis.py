import os
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "results/final_health_score_monthly.csv"

OUTPUT_CSV = "results/signal_correlation_analysis.csv"

OUTPUT_PLOT = "results/signal_vs_recall.png"

os.makedirs("results", exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("SIGNAL-BY-SIGNAL ANALYSIS")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print("\nRows loaded:", len(df))


# ============================================================
# SIGNALS TO ANALYZE
# ============================================================

signals = {
    "Confidence": "mean_confidence",
    "Entropy": "mean_entropy",
    "Feature Drift (KS)": "mean_ks",
    "Prediction Shift": "prediction_shift_pct",
    "Combined Health Score": "health_score"
}


# ============================================================
# CORRELATION WITH RECALL
# ============================================================

results = []

print("\n")
print("=" * 70)
print("CORRELATION WITH OBSERVED RECALL")
print("=" * 70)

for signal_name, column in signals.items():

    correlation = df[column].corr(
        df["recall"]
    )

    results.append(
        {
            "signal": signal_name,
            "column": column,
            "correlation_with_recall": correlation
        }
    )

    print(
        f"{signal_name:25s}: "
        f"{correlation:.4f}"
    )


# ============================================================
# CORRELATION WITH F1
# ============================================================

print("\n")
print("=" * 70)
print("CORRELATION WITH OBSERVED F1")
print("=" * 70)

for result in results:

    column = result["column"]

    correlation = df[column].corr(
        df["f1"]
    )

    result["correlation_with_f1"] = correlation

    print(
        f"{result['signal']:25s}: "
        f"{correlation:.4f}"
    )


# ============================================================
# SAVE CORRELATION RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ============================================================
# PRINT TABLE
# ============================================================

print("\n")
print("=" * 70)
print("FINAL SIGNAL COMPARISON")
print("=" * 70)

print(
    results_df.to_string(index=False)
)


# ============================================================
# PLOT SIGNALS VS RECALL
# ============================================================

fig, axes = plt.subplots(
    3,
    2,
    figsize=(14, 14)
)

axes = axes.flatten()


for i, (signal_name, column) in enumerate(
    signals.items()
):

    axes[i].scatter(
        df[column],
        df["recall"]
    )

    axes[i].set_xlabel(
        signal_name
    )

    axes[i].set_ylabel(
        "Observed Recall"
    )

    axes[i].set_title(
        f"{signal_name} vs Recall"
    )

    # Add correlation value

    correlation = df[column].corr(
        df["recall"]
    )

    axes[i].text(
        0.05,
        0.90,
        f"r = {correlation:.3f}",
        transform=axes[i].transAxes
    )


# Hide unused sixth subplot

if len(signals) < len(axes):

    for j in range(
        len(signals),
        len(axes)
    ):

        axes[j].axis("off")


plt.tight_layout()

plt.savefig(
    OUTPUT_PLOT,
    dpi=300
)

plt.close()


# ============================================================
# YEAR-BY-YEAR CORRELATION
# ============================================================

print("\n")
print("=" * 70)
print("YEAR-BY-YEAR CORRELATION WITH RECALL")
print("=" * 70)

year_results = []

for year in sorted(
    df["year"].unique()
):

    year_df = df[
        df["year"] == year
    ]

    for signal_name, column in signals.items():

        if (
            year_df[column].nunique() <= 1
            or year_df["recall"].nunique() <= 1
        ):
            correlation = None

        else:
            correlation = year_df[
                column
            ].corr(
                year_df["recall"]
            )

        year_results.append(
            {
                "year": year,
                "signal": signal_name,
                "correlation_with_recall":
                    correlation
            }
        )


year_results_df = pd.DataFrame(
    year_results
)

year_results_df.to_csv(
    "results/yearly_signal_correlations.csv",
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 70)
print("FILES CREATED")
print("=" * 70)

print(
    "results/signal_correlation_analysis.csv"
)

print(
    "results/yearly_signal_correlations.csv"
)

print(
    "results/signal_vs_recall.png"
)

print("\nAnalysis completed successfully.")