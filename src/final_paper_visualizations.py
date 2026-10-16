import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RESULTS = "results"
OUTPUT = "results/paper_figures"

os.makedirs(OUTPUT, exist_ok=True)


# =========================================================
# Helper: make time series gap-aware
# =========================================================

def make_gap_aware(df, date_column="month"):
    """
    Converts monthly observations into a complete monthly index.
    Missing months are inserted as NaN so matplotlib does not
    draw misleading lines across large temporal gaps.
    """

    df = df.copy()

    df[date_column] = pd.to_datetime(
        df[date_column],
        errors="coerce"
    )

    df = df.dropna(
        subset=[date_column]
    )

    # Convert dates to monthly periods
    df[date_column] = (
        df[date_column]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    df = df.sort_values(date_column)

    # Remove accidental duplicate months
    df = df.drop_duplicates(
        subset=[date_column],
        keep="first"
    )

    # Create continuous monthly index
    full_index = pd.date_range(
        start=df[date_column].min(),
        end=df[date_column].max(),
        freq="MS"
    )

    df = (
        df.set_index(date_column)
        .reindex(full_index)
    )

    df.index.name = date_column

    return df.reset_index()


# =========================================================
# 1. LAMDA Lead-Time Spearman Heatmap
# =========================================================

lead = pd.read_csv(
    os.path.join(
        RESULTS,
        "lead_time_analysis.csv"
    )
)

lamda = lead[
    lead["Dataset"] == "LAMDA"
].copy()

heatmap_data = lamda.pivot_table(
    index=["Model", "Signal"],
    columns="Lead Months",
    values="Spearman r"
)

plt.figure(figsize=(10, 14))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".2f",
    center=0,
    cmap="coolwarm"
)

plt.title(
    "LAMDA: Lead-Time Spearman Correlation with Future Recall"
)

plt.xlabel(
    "Lead Time (Months)"
)

plt.ylabel(
    "Model / Signal"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT,
        "fig1_lamda_lead_time_spearman_heatmap.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 2. LAMDA Random Forest Performance Over Time
#    GAP-AWARE VERSION
# =========================================================

rf = pd.read_csv(
    os.path.join(
        RESULTS,
        "multi_year_health_signals.csv"
    )
)

rf = make_gap_aware(rf)

plt.figure(figsize=(14, 6))

plt.plot(
    rf["month"],
    rf["recall"],
    label="Recall",
    marker="o",
    markersize=3
)

plt.plot(
    rf["month"],
    rf["f1"],
    label="F1",
    marker="o",
    markersize=3
)

plt.xlabel(
    "Month"
)

plt.ylabel(
    "Performance"
)

plt.title(
    "LAMDA Random Forest: Recall and F1 Over Time"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.xlim(
    pd.Timestamp("2017-01-01"),
    pd.Timestamp("2024-12-31")
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT,
        "fig2_lamda_rf_performance_over_time_gap_aware.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 3. LAMDA Random Forest Health Signals
#    GAP-AWARE VERSION
# =========================================================

fig, axes = plt.subplots(
    4,
    1,
    figsize=(14, 12),
    sharex=True
)

signals = [
    ("mean_confidence", "Mean Confidence"),
    ("mean_entropy", "Mean Entropy"),
    ("mean_ks", "Mean Feature Drift (KS)"),
    ("prediction_shift_pct", "Prediction Shift (%)")
]

for ax, (column, title) in zip(
    axes,
    signals
):

    ax.plot(
        rf["month"],
        rf[column],
        marker="o",
        markersize=3
    )

    ax.set_ylabel(
        title
    )

    ax.grid(
        alpha=0.3
    )

axes[-1].set_xlabel(
    "Month"
)

fig.suptitle(
    "LAMDA Random Forest Model-Health Signals",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT,
        "fig3_lamda_rf_health_signals_gap_aware.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 4. Feature Drift vs Next-Month Recall
# =========================================================

rf_original = pd.read_csv(
    os.path.join(
        RESULTS,
        "multi_year_health_signals.csv"
    )
)

rf_original["month"] = pd.to_datetime(
    rf_original["month"],
    errors="coerce"
)

rf_original = rf_original.sort_values(
    "month"
)

rf_original["next_recall"] = (
    rf_original["recall"].shift(-1)
)

plot_data = rf_original[
    [
        "mean_ks",
        "next_recall"
    ]
].dropna()

plt.figure(figsize=(8, 6))

plt.scatter(
    plot_data["mean_ks"],
    plot_data["next_recall"]
)

plt.xlabel(
    "Feature Drift (Mean KS)"
)

plt.ylabel(
    "Next-Month Recall"
)

plt.title(
    "LAMDA Random Forest: Feature Drift vs Next-Month Recall"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT,
        "fig4_feature_drift_vs_future_recall.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 5. Prediction Shift vs Next-Month Recall
# =========================================================

plot_data = rf_original[
    [
        "prediction_shift_pct",
        "next_recall"
    ]
].dropna()

plt.figure(figsize=(8, 6))

plt.scatter(
    plot_data["prediction_shift_pct"],
    plot_data["next_recall"]
)

plt.xlabel(
    "Prediction Shift (%)"
)

plt.ylabel(
    "Next-Month Recall"
)

plt.title(
    "LAMDA Random Forest: Prediction Shift vs Next-Month Recall"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT,
        "fig5_prediction_shift_vs_future_recall.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 6. Cross-Dataset / Model Heatmaps
#    1-Month and 2-Month Spearman Correlations
# =========================================================

lead["Model"] = lead["Model"].astype(str)
lead["Dataset"] = lead["Dataset"].astype(str)
lead["Signal"] = lead["Signal"].astype(str)

lead["Dataset-Model"] = (
    lead["Dataset"] +
    " — " +
    lead["Model"]
)

# ---- 1 month ----

one_month = lead[
    lead["Lead Months"] == 1
].pivot_table(
    index="Dataset-Model",
    columns="Signal",
    values="Spearman r"
)

# ---- 2 months ----

two_month = lead[
    lead["Lead Months"] == 2
].pivot_table(
    index="Dataset-Model",
    columns="Signal",
    values="Spearman r"
)


# Create consistent signal ordering
signal_order = [
    "Confidence",
    "Entropy",
    "Feature Drift",
    "Prediction Shift"
]

one_month = one_month.reindex(
    columns=[
        x for x in signal_order
        if x in one_month.columns
    ]
)

two_month = two_month.reindex(
    columns=[
        x for x in signal_order
        if x in two_month.columns
    ]
)


# Consistent row ordering
dataset_order = [
    "LAMDA",
    "BODMAS",
    "EMBER"
]

model_order = [
    "Random Forest",
    "Logistic Regression",
    "XGBoost",
    "LightGBM"
]

desired_rows = []

for dataset in dataset_order:

    for model in model_order:

        row_name = (
            dataset +
            " — " +
            model
        )

        if row_name in one_month.index:
            desired_rows.append(
                row_name
            )

one_month = one_month.reindex(
    desired_rows
)

two_month = two_month.reindex(
    desired_rows
)


# ---- Plot both heatmaps ----

fig, axes = plt.subplots(
    2,
    1,
    figsize=(12, 16)
)

sns.heatmap(
    one_month,
    annot=True,
    fmt=".2f",
    center=0,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    ax=axes[0]
)

axes[0].set_title(
    "One-Month Lead: Spearman Correlation with Future Recall"
)

axes[0].set_xlabel(
    "Health Signal"
)

axes[0].set_ylabel(
    "Dataset — Model"
)


sns.heatmap(
    two_month,
    annot=True,
    fmt=".2f",
    center=0,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    ax=axes[1]
)

axes[1].set_title(
    "Two-Month Lead: Spearman Correlation with Future Recall"
)

axes[1].set_xlabel(
    "Health Signal"
)

axes[1].set_ylabel(
    "Dataset — Model"
)

fig.suptitle(
    "Cross-Dataset and Model Lead-Time Associations",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT,
        "fig6_cross_dataset_model_lead_time_heatmaps.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 7. LAMDA Ablation Analysis
# =========================================================

ablation = pd.read_csv(
    os.path.join(
        RESULTS,
        "ablation_analysis_results.csv"
    )
)

lamda_ablation = ablation[
    ablation["Dataset"] == "LAMDA"
]

pivot = lamda_ablation.pivot_table(
    index="Experiment",
    columns="Model",
    values="F1"
)

plt.figure(figsize=(12, 7))

sns.heatmap(
    pivot,
    annot=True,
    fmt=".2f",
    vmin=0,
    vmax=1,
    cmap="viridis"
)

plt.title(
    "LAMDA Ablation Analysis: Warning F1"
)

plt.xlabel(
    "Model"
)

plt.ylabel(
    "Configuration"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT,
        "fig7_lamda_ablation_f1.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# FINAL OUTPUT
# =========================================================

print("=" * 80)
print("FINAL PAPER VISUALIZATIONS")
print("=" * 80)

print("\nFigures saved to:")
print(OUTPUT)

for filename in sorted(
    os.listdir(OUTPUT)
):
    print(" -", filename)