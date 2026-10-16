import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RESULTS = "results"
OUTPUT = "results/model_comparison"

os.makedirs(OUTPUT, exist_ok=True)


# =========================================================
# MODEL NAMES
# =========================================================

MODELS = [
    "Random Forest",
    "Logistic Regression",
    "XGBoost",
    "LightGBM"
]

DATASETS = [
    "LAMDA",
    "BODMAS",
    "EMBER"
]


# =========================================================
# FILE MAPPING
# =========================================================

monitoring_files = {
    ("LAMDA", "Random Forest"):
        "multi_year_health_signals.csv",

    ("LAMDA", "Logistic Regression"):
        "lamda_logistic_regression_monthly_monitoring.csv",

    ("LAMDA", "XGBoost"):
        "lamda_xgboost_monthly_monitoring.csv",

    ("LAMDA", "LightGBM"):
        "lamda_lightgbm_monthly_monitoring.csv",

    ("BODMAS", "Random Forest"):
        "bodmas_random_forest_monthly_monitoring.csv",

    ("BODMAS", "Logistic Regression"):
        "bodmas_logistic_regression_monthly_monitoring.csv",

    ("BODMAS", "XGBoost"):
        "bodmas_xgboost_monthly_monitoring.csv",

    ("BODMAS", "LightGBM"):
        "bodmas_lightgbm_monthly_monitoring.csv",

    ("EMBER", "Random Forest"):
        "ember_random_forest_monthly_monitoring.csv",

    ("EMBER", "Logistic Regression"):
        "ember_logistic_regression_monthly_monitoring.csv",

    ("EMBER", "XGBoost"):
        "ember_xgboost_monthly_monitoring.csv",

    ("EMBER", "LightGBM"):
        "ember_lightgbm_monthly_monitoring.csv"
}


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def find_column(df, possible_names):
    """
    Find the first matching column from a list of possibilities.
    """
    for name in possible_names:
        if name in df.columns:
            return name

    return None


def weighted_metric(df, column, weight_column):
    """
    Calculate weighted average of a metric using sample count.
    """
    if column not in df.columns:
        return None

    if weight_column not in df.columns:
        return df[column].mean()

    valid = df[
        df[column].notna() &
        df[weight_column].notna()
    ].copy()

    if len(valid) == 0:
        return None

    return (
        (valid[column] * valid[weight_column]).sum()
        / valid[weight_column].sum()
    )


# =========================================================
# 1. CLASSIFICATION MODEL COMPARISON
# =========================================================

performance_rows = []

for dataset in DATASETS:

    for model in MODELS:

        filename = monitoring_files[
            (dataset, model)
        ]

        filepath = os.path.join(
            RESULTS,
            filename
        )

        if not os.path.exists(filepath):
            print(
                f"WARNING: File not found: {filepath}"
            )
            continue

        df = pd.read_csv(filepath)

        # -------------------------------------------------
        # Remove rows that are not actual deployment
        # observations where possible.
        # -------------------------------------------------

        if "month" in df.columns:

            df["month"] = pd.to_datetime(
                df["month"],
                errors="coerce"
            )

            df = df.dropna(
                subset=["month"]
            )

        # Detect sample column
        sample_col = find_column(
            df,
            [
                "samples",
                "sample_count",
                "n_samples"
            ]
        )

        # -------------------------------------------------
        # For EMBER:
        # deployment period is July-Dec 2018.
        # The monitoring file already contains deployment
        # months, so no additional filtering is needed.
        #
        # For BODMAS:
        # deployment is 2020.
        #
        # For LAMDA:
        # use later monitoring observations.
        # -------------------------------------------------

        if dataset == "BODMAS":

            df["month"] = pd.to_datetime(
                df["month"],
                errors="coerce"
            )

            df = df[
                df["month"].dt.year == 2020
            ]

        elif dataset == "EMBER":

            df["month"] = pd.to_datetime(
                df["month"],
                errors="coerce"
            )

            df = df[
                (
                    (df["month"].dt.year == 2018) &
                    (df["month"].dt.month >= 7)
                )
            ]

        elif dataset == "LAMDA":

            # Use later deployment period:
            # 2017-2019 and 2023-2024.
            df["month"] = pd.to_datetime(
                df["month"],
                errors="coerce"
            )

            df = df[
                (
                    (
                        df["month"].dt.year >= 2017
                    ) &
                    (
                        df["month"].dt.year <= 2019
                    )
                )
                |
                (
                    df["month"].dt.year >= 2023
                )
            ]

        row = {
            "Dataset": dataset,
            "Model": model,
            "Observations": len(df)
        }

        # Classification metrics
        for metric in [
            "accuracy",
            "precision",
            "recall",
            "f1"
        ]:

            value = weighted_metric(
                df,
                metric,
                sample_col
            )

            row[
                metric.capitalize()
            ] = value

        performance_rows.append(row)


performance = pd.DataFrame(
    performance_rows
)

performance.to_csv(
    os.path.join(
        OUTPUT,
        "model_performance_comparison.csv"
    ),
    index=False
)

print("\nMODEL PERFORMANCE COMPARISON")
print("=" * 80)
print(
    performance.to_string(
        index=False
    )
)


# =========================================================
# 2. PERFORMANCE HEATMAP — F1
# =========================================================

if len(performance) > 0:

    f1_pivot = performance.pivot(
        index="Dataset",
        columns="Model",
        values="F1"
    )

    # Keep desired order
    f1_pivot = f1_pivot.reindex(
        index=DATASETS,
        columns=MODELS
    )

    plt.figure(
        figsize=(12, 5)
    )

    sns.heatmap(
        f1_pivot,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    plt.title(
        "Model F1 Comparison Across Datasets"
    )

    plt.xlabel(
        "Model"
    )

    plt.ylabel(
        "Dataset"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT,
            "model_f1_comparison_heatmap.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# 3. PERFORMANCE COMPARISON — ALL METRICS
# =========================================================

if len(performance) > 0:

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10)
    )

    metrics = [
        ("Accuracy", axes[0, 0]),
        ("Precision", axes[0, 1]),
        ("Recall", axes[1, 0]),
        ("F1", axes[1, 1])
    ]

    for metric, ax in metrics:

        pivot = performance.pivot(
            index="Dataset",
            columns="Model",
            values=metric
        )

        pivot = pivot.reindex(
            index=DATASETS,
            columns=MODELS
        )

        pivot.plot(
            kind="bar",
            ax=ax
        )

        ax.set_title(
            f"{metric} Comparison"
        )

        ax.set_ylabel(
            metric
        )

        ax.set_xlabel(
            "Dataset"
        )

        ax.set_ylim(
            0,
            1
        )

        ax.grid(
            axis="y",
            alpha=0.3
        )

        ax.legend(
            fontsize=8
        )

    fig.suptitle(
        "Classification Performance Comparison Across Models",
        fontsize=15
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT,
            "model_performance_all_metrics.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# 4. LEAD-TIME MODEL COMPARISON
# =========================================================

lead_file = os.path.join(
    RESULTS,
    "lead_time_analysis.csv"
)

if os.path.exists(lead_file):

    lead = pd.read_csv(
        lead_file
    )

    # -----------------------------------------------------
    # Use Spearman correlation because this is the primary
    # lead-time visualization used in the final figures.
    # -----------------------------------------------------

    lead_summary = lead[
        [
            "Dataset",
            "Model",
            "Signal",
            "Lead Months",
            "Spearman r",
            "Spearman p"
        ]
    ].copy()

    lead_summary.to_csv(
        os.path.join(
            OUTPUT,
            "model_lead_time_comparison.csv"
        ),
        index=False
    )

    print("\nLEAD-TIME MODEL COMPARISON")
    print("=" * 80)
    print(
        lead_summary.to_string(
            index=False
        )
    )


    # -----------------------------------------------------
    # 1-month lead model comparison
    # -----------------------------------------------------

    one_month = lead[
        lead["Lead Months"] == 1
    ].copy()

    one_month["Dataset-Model"] = (
        one_month["Dataset"] +
        " — " +
        one_month["Model"]
    )

    one_month_pivot = one_month.pivot_table(
        index="Dataset-Model",
        columns="Signal",
        values="Spearman r"
    )

    plt.figure(
        figsize=(12, 14)
    )

    sns.heatmap(
        one_month_pivot,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1
    )

    plt.title(
        "Model Comparison: One-Month Lead Spearman Correlation"
    )

    plt.xlabel(
        "Health Signal"
    )

    plt.ylabel(
        "Dataset — Model"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT,
            "model_comparison_one_month_lead.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # -----------------------------------------------------
    # 2-month lead model comparison
    # -----------------------------------------------------

    two_month = lead[
        lead["Lead Months"] == 2
    ].copy()

    two_month["Dataset-Model"] = (
        two_month["Dataset"] +
        " — " +
        two_month["Model"]
    )

    two_month_pivot = two_month.pivot_table(
        index="Dataset-Model",
        columns="Signal",
        values="Spearman r"
    )

    plt.figure(
        figsize=(12, 14)
    )

    sns.heatmap(
        two_month_pivot,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1
    )

    plt.title(
        "Model Comparison: Two-Month Lead Spearman Correlation"
    )

    plt.xlabel(
        "Health Signal"
    )

    plt.ylabel(
        "Dataset — Model"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT,
            "model_comparison_two_month_lead.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# 5. WARNING-SYSTEM MODEL COMPARISON
# =========================================================

warning_file = os.path.join(
    RESULTS,
    "lamda_4model_warning_summary.csv"
)

if os.path.exists(warning_file):

    warning = pd.read_csv(
        warning_file
    )

    print("\nWARNING SYSTEM COMPARISON")
    print("=" * 80)
    print(
        warning.to_string(
            index=False
        )
    )

    warning.to_csv(
        os.path.join(
            OUTPUT,
            "lamda_warning_model_comparison.csv"
        ),
        index=False
    )

    # -----------------------------------------------------
    # Warning F1
    # -----------------------------------------------------

    if "F1" in warning.columns:

        plt.figure(
            figsize=(10, 6)
        )

        plt.bar(
            warning["Model"],
            warning["F1"]
        )

        plt.ylabel(
            "Warning F1"
        )

        plt.xlabel(
            "Model"
        )

        plt.title(
            "Warning-System F1 Comparison Across Models"
        )

        plt.ylim(
            0,
            1
        )

        plt.xticks(
            rotation=20
        )

        plt.grid(
            axis="y",
            alpha=0.3
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                OUTPUT,
                "warning_f1_model_comparison.png"
            ),
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


# =========================================================
# 6. FINAL SUMMARY TABLE
# =========================================================

summary_rows = []

for dataset in DATASETS:

    subset = performance[
        performance["Dataset"] == dataset
    ]

    for _, row in subset.iterrows():

        summary_rows.append({
            "Dataset":
                row["Dataset"],

            "Model":
                row["Model"],

            "Accuracy":
                row["Accuracy"],

            "Precision":
                row["Precision"],

            "Recall":
                row["Recall"],

            "F1":
                row["F1"]
        })


final_summary = pd.DataFrame(
    summary_rows
)

final_summary.to_csv(
    os.path.join(
        OUTPUT,
        "FINAL_MODEL_COMPARISON_TABLE.csv"
    ),
    index=False
)


# =========================================================
# DONE
# =========================================================

print("\n")
print("=" * 80)
print("MODEL COMPARISON ANALYSIS COMPLETE")
print("=" * 80)

print("\nOutput directory:")
print(
    OUTPUT
)

print("\nGenerated files:")

for filename in sorted(
    os.listdir(OUTPUT)
):

    print(
        " -",
        filename
    )