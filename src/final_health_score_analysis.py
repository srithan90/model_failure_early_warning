import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "results/multi_year_health_signals.csv"

MONTHLY_OUTPUT = "results/final_health_score_monthly.csv"
SUMMARY_OUTPUT = "results/final_health_summary.csv"
LEAD_LAG_OUTPUT = "results/lead_lag_analysis.csv"
LEAD_LAG_SUMMARY_OUTPUT = "results/lead_lag_summary.csv"

HEALTH_PLOT = "results/health_score_over_time.png"
RECALL_PLOT = "results/recall_vs_health_score.png"

os.makedirs("results", exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("FINAL HEALTH-SCORE ANALYSIS")
print("=" * 70)

print("\nLoading:", INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

print("Rows loaded:", len(df))

print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# CREATE DATE AND YEAR
# ============================================================

# Your CSV stores month as values such as:
# 2017-01
# 2017-02
# 2018-01
# etc.

df["date"] = pd.to_datetime(df["month"])

df["year"] = df["date"].dt.year

df = df.sort_values("date").reset_index(drop=True)


# ============================================================
# REFERENCE VALUES
# ============================================================

# 2016 reference period

REFERENCE_CONFIDENCE = 0.9287
REFERENCE_ENTROPY = 0.2491

REFERENCE_RECALL = 0.9259

DEGRADATION_THRESHOLD = REFERENCE_RECALL - 0.10

# We do not have positive_count in the existing CSV.
# "samples" is available, so for this analysis we do not
# impose the positive-sample filter here.
#
# Important:
# This means degradation should be interpreted together with
# the class-balance limitations already observed in the data.

print("\nReference values:")
print("Reference confidence :", REFERENCE_CONFIDENCE)
print("Reference entropy    :", REFERENCE_ENTROPY)
print("Reference recall     :", REFERENCE_RECALL)
print("Degradation threshold:", DEGRADATION_THRESHOLD)


# ============================================================
# NORMALIZE HEALTH SIGNALS
# ============================================================

# Confidence:
# Lower confidence = greater deterioration.

df["confidence_deterioration"] = (
    (REFERENCE_CONFIDENCE - df["mean_confidence"])
    / REFERENCE_CONFIDENCE
)

df["confidence_deterioration"] = (
    df["confidence_deterioration"].clip(lower=0)
)


# Entropy:
# Higher entropy = greater uncertainty.

df["entropy_deterioration"] = (
    (df["mean_entropy"] - REFERENCE_ENTROPY)
    / REFERENCE_ENTROPY
)

df["entropy_deterioration"] = (
    df["entropy_deterioration"].clip(lower=0)
)


# Feature drift:
# Higher KS = greater distributional change.

df["feature_drift_score"] = (
    df["mean_ks"].clip(lower=0)
)


# Prediction-distribution shift:
# Your CSV stores this as prediction_shift_pct.

df["prediction_shift_score"] = (
    df["prediction_shift_pct"].clip(lower=0)
)


# ============================================================
# ROBUST SCALING
# ============================================================

def robust_scale(series):

    median = series.median()

    q75 = series.quantile(0.75)

    q25 = series.quantile(0.25)

    iqr = q75 - q25

    if iqr == 0:
        return pd.Series(
            np.zeros(len(series)),
            index=series.index
        )

    return (
        (series - median) / iqr
    ).clip(lower=0)


df["confidence_scaled"] = robust_scale(
    df["confidence_deterioration"]
)

df["entropy_scaled"] = robust_scale(
    df["entropy_deterioration"]
)

df["feature_drift_scaled"] = robust_scale(
    df["feature_drift_score"]
)

df["prediction_shift_scaled"] = robust_scale(
    df["prediction_shift_score"]
)


# ============================================================
# COMBINED HEALTH SCORE
# ============================================================

# Higher score = more evidence of model-health deterioration.
#
# This is a monitoring score.
# It is NOT a probability of model failure.

df["health_score"] = (
    df["confidence_scaled"]
    + df["entropy_scaled"]
    + df["feature_drift_scaled"]
    + df["prediction_shift_scaled"]
) / 4.0


# ============================================================
# HEALTH SCORE CATEGORIES
# ============================================================

q50 = df["health_score"].quantile(0.50)

q75 = df["health_score"].quantile(0.75)


def classify_health(score):

    if score <= q50:
        return "Healthy"

    elif score <= q75:
        return "Warning"

    else:
        return "Possible Model Failure"


df["health_state"] = df["health_score"].apply(
    classify_health
)


# ============================================================
# PERSISTENCE
# ============================================================

df["warning_or_worse"] = (
    df["health_state"] != "Healthy"
)


df["persistent_warning"] = (
    df["warning_or_worse"]
    & df["warning_or_worse"].shift(
        1,
        fill_value=False
    )
)


# ============================================================
# PERFORMANCE DEGRADATION
# ============================================================

df["performance_degraded"] = (
    df["recall"] < DEGRADATION_THRESHOLD
)


# ============================================================
# WARNING BEFORE DEGRADATION
# ============================================================

df["warning_before_degradation"] = False


for i in range(len(df)):

    if not df.loc[i, "performance_degraded"]:
        continue

    previous_rows = df.iloc[:i]

    if len(previous_rows) == 0:
        continue

    previous_warning = previous_rows[
        previous_rows["persistent_warning"]
    ]

    if len(previous_warning) > 0:

        latest_warning_date = (
            previous_warning["date"].max()
        )

        if latest_warning_date < df.loc[i, "date"]:

            df.loc[
                i,
                "warning_before_degradation"
            ] = True


# ============================================================
# LEAD/LAG ANALYSIS
# ============================================================

print("\n")
print("=" * 70)
print("LEAD/LAG ANALYSIS")
print("=" * 70)


lead_lag_results = []


for year in sorted(df["year"].unique()):

    year_df = df[
        df["year"] == year
    ].copy()

    if len(year_df) < 3:
        continue

    for lag in [-2, -1, 0, 1, 2]:

        shifted_recall = (
            year_df["recall"].shift(lag)
        )

        valid = pd.concat(
            [
                year_df["health_score"],
                shifted_recall
            ],
            axis=1
        ).dropna()

        if len(valid) < 3:

            correlation = np.nan

        else:

            correlation = (
                valid.iloc[:, 0]
                .corr(valid.iloc[:, 1])
            )

        lead_lag_results.append(
            {
                "year": year,
                "lag_months": lag,
                "correlation": correlation,
                "observations": len(valid)
            }
        )


lead_lag_df = pd.DataFrame(
    lead_lag_results
)

lead_lag_df.to_csv(
    LEAD_LAG_OUTPUT,
    index=False
)


# ============================================================
# OVERALL LEAD/LAG
# ============================================================

overall_results = []


for lag in [-2, -1, 0, 1, 2]:

    shifted_recall = (
        df["recall"].shift(lag)
    )

    valid = pd.concat(
        [
            df["health_score"],
            shifted_recall
        ],
        axis=1
    ).dropna()

    if len(valid) < 3:

        correlation = np.nan

    else:

        correlation = (
            valid.iloc[:, 0]
            .corr(valid.iloc[:, 1])
        )

    overall_results.append(
        {
            "lag_months": lag,
            "correlation": correlation,
            "observations": len(valid)
        }
    )


overall_lag_df = pd.DataFrame(
    overall_results
)

overall_lag_df.to_csv(
    LEAD_LAG_SUMMARY_OUTPUT,
    index=False
)


# ============================================================
# YEARLY SUMMARY
# ============================================================

summary = []


for year in sorted(df["year"].unique()):

    year_df = df[
        df["year"] == year
    ]

    warning_months = (
        year_df["health_state"]
        != "Healthy"
    ).sum()

    persistent_months = (
        year_df["persistent_warning"]
    ).sum()

    degraded_months = (
        year_df["performance_degraded"]
    ).sum()

    summary.append(
        {
            "year": year,
            "months": len(year_df),

            "mean_health_score":
                year_df["health_score"].mean(),

            "mean_confidence":
                year_df["mean_confidence"].mean(),

            "mean_entropy":
                year_df["mean_entropy"].mean(),

            "mean_feature_KS":
                year_df["mean_ks"].mean(),

            "mean_prediction_shift":
                year_df[
                    "prediction_shift_pct"
                ].mean(),

            "mean_recall":
                year_df["recall"].mean(),

            "mean_f1":
                year_df["f1"].mean(),

            "warning_months":
                warning_months,

            "persistent_warning_months":
                persistent_months,

            "degraded_months":
                degraded_months
        }
    )


summary_df = pd.DataFrame(
    summary
)

summary_df.to_csv(
    SUMMARY_OUTPUT,
    index=False
)


# ============================================================
# SAVE MONTHLY RESULTS
# ============================================================

df.to_csv(
    MONTHLY_OUTPUT,
    index=False
)


# ============================================================
# PRINT YEARLY SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("YEARLY SUMMARY")
print("=" * 70)

print(
    summary_df.to_string(index=False)
)


# ============================================================
# PRINT LEAD/LAG RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("OVERALL LEAD/LAG CORRELATION")
print("=" * 70)

print(
    overall_lag_df.to_string(index=False)
)


# ============================================================
# PRINT DEGRADATION SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("DEGRADATION SUMMARY")
print("=" * 70)

print(
    "Reference recall:",
    REFERENCE_RECALL
)

print(
    "Degradation threshold:",
    DEGRADATION_THRESHOLD
)

print(
    "Total degraded months:",
    int(
        df["performance_degraded"].sum()
    )
)

print(
    "Total warning months:",
    int(
        (
            df["health_state"]
            != "Healthy"
        ).sum()
    )
)

print(
    "Total persistent warning months:",
    int(
        df["persistent_warning"].sum()
    )
)

print(
    "Degraded months preceded by warning:",
    int(
        df[
            "warning_before_degradation"
        ].sum()
    )
)


# ============================================================
# PLOT 1
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["date"],
    df["health_score"],
    marker="o"
)

plt.axhline(
    q50,
    linestyle="--",
    label="Healthy/Warning boundary"
)

plt.axhline(
    q75,
    linestyle="--",
    label="Warning/Failure boundary"
)

plt.xlabel("Month")

plt.ylabel("Health Score")

plt.title(
    "Model Health Score Over Time"
)

plt.xticks(
    rotation=45
)

plt.legend()

plt.tight_layout()

plt.savefig(
    HEALTH_PLOT,
    dpi=300
)

plt.close()


# ============================================================
# PLOT 2
# ============================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    df["health_score"],
    df["recall"]
)

plt.xlabel(
    "Health Score"
)

plt.ylabel(
    "Observed Recall"
)

plt.title(
    "Model Health Score vs Observed Recall"
)

plt.tight_layout()

plt.savefig(
    RECALL_PLOT,
    dpi=300
)

plt.close()


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 70)
print("FILES CREATED")
print("=" * 70)

print(MONTHLY_OUTPUT)
print(SUMMARY_OUTPUT)
print(LEAD_LAG_OUTPUT)
print(LEAD_LAG_SUMMARY_OUTPUT)
print(HEALTH_PLOT)
print(RECALL_PLOT)

print("\nAnalysis completed successfully.")