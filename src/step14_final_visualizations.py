"""
Final visualization script for:
Model Failure Early-Warning for Deployed Machine Learning Systems

Creates:
1. Frozen Model Recall over time
2. Model Health Signals over time
3. Feature Drift vs Recall
4. Prediction Shift vs Recall
5. Lead/Lag: signal at month t vs Recall at t+1
6. Health Score / Warning Timeline
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

SIGNALS_FILE = RESULTS / "multi_year_health_signals.csv"
HEALTH_FILE = RESULTS / "final_health_score_monthly.csv"


# ============================================================
# LOAD DATA
# ============================================================

if not SIGNALS_FILE.exists():
    raise FileNotFoundError(f"Missing: {SIGNALS_FILE}")

signals = pd.read_csv(SIGNALS_FILE)

signals["date"] = pd.to_datetime(signals["month"])

signals = signals.sort_values("date").reset_index(drop=True)


# ============================================================
# FIGURE 1
# Frozen Model Recall Over Time
# ============================================================

fig, ax = plt.subplots(figsize=(14, 6))

# Plot each year separately.
# This prevents a false line from 2019 directly to 2023.
for year, part in signals.groupby(
    signals["date"].dt.year,
    sort=True
):
    ax.plot(
        part["date"],
        part["recall"],
        marker="o",
        linewidth=1.5,
        label=str(year),
    )


ax.axhline(
    0.9259,
    linestyle="--",
    linewidth=1.2,
    label="2016 Reference Recall",
)

ax.set_title(
    "Frozen Model Recall Over Time"
)

ax.set_xlabel("Time")

ax.set_ylabel("Recall")

ax.set_ylim(0, 1.05)

ax.grid(alpha=0.25)

ax.legend(
    title="Deployment year",
    ncol=3
)

fig.autofmt_xdate()

plt.tight_layout()

fig.savefig(
    RESULTS / "step13_recall_over_time.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# FIGURE 2
# Model Health Signals Over Time
# ============================================================

fig, axes = plt.subplots(
    4,
    1,
    figsize=(14, 10),
    sharex=True
)


health_series = [
    ("mean_confidence", "Confidence"),
    ("mean_entropy", "Entropy"),
    ("mean_ks", "Mean KS Feature Drift"),
    ("prediction_shift_pct", "Prediction Shift (%)"),
]


for ax, (column, label) in zip(
    axes,
    health_series
):

    # Plot each deployment year separately.
    for year, part in signals.groupby(
        signals["date"].dt.year,
        sort=True
    ):

        ax.plot(
            part["date"],
            part[column],
            linewidth=1.5,
        )

    ax.set_ylabel(label)

    ax.grid(alpha=0.20)


axes[0].set_title(
    "Model Health Signals Over Time"
)

axes[-1].set_xlabel("Time")

fig.autofmt_xdate()

plt.tight_layout()

fig.savefig(
    RESULTS / "step13_health_signals_over_time.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# FIGURE 3
# Feature Drift vs Recall
# ============================================================

valid = signals.dropna(
    subset=[
        "mean_ks",
        "recall"
    ]
).copy()


pearson_r, pearson_p = pearsonr(
    valid["mean_ks"],
    valid["recall"]
)


fig, ax = plt.subplots(
    figsize=(9, 6)
)


ax.scatter(
    valid["mean_ks"],
    valid["recall"],
    s=40,
)


# Regression line
coef = np.polyfit(
    valid["mean_ks"],
    valid["recall"],
    1
)


x_line = np.linspace(
    valid["mean_ks"].min(),
    valid["mean_ks"].max(),
    100
)


y_line = (
    coef[0] * x_line
    + coef[1]
)


ax.plot(
    x_line,
    y_line,
    linestyle="--",
    linewidth=1.2
)


ax.set_title(
    "Feature Drift vs Model Recall"
)

ax.set_xlabel(
    "Mean KS Feature Drift"
)

ax.set_ylabel(
    "Recall"
)

ax.grid(alpha=0.25)


ax.text(
    0.02,
    0.04,
    f"Pearson r = {pearson_r:.3f}\n"
    f"p = {pearson_p:.4g}",
    transform=ax.transAxes,
    bbox=dict(
        facecolor="white",
        alpha=0.8
    ),
)


plt.tight_layout()


fig.savefig(
    RESULTS / "step13_feature_drift_vs_recall.png",
    dpi=300,
    bbox_inches="tight",
)


plt.close(fig)


# ============================================================
# FIGURE 4
# Prediction Shift vs Recall
# ============================================================

valid = signals.dropna(
    subset=[
        "prediction_shift_pct",
        "recall"
    ]
).copy()


pearson_r, pearson_p = pearsonr(
    valid["prediction_shift_pct"],
    valid["recall"]
)


fig, ax = plt.subplots(
    figsize=(9, 6)
)


ax.scatter(
    valid["prediction_shift_pct"],
    valid["recall"],
    s=40,
)


# Regression line
coef = np.polyfit(
    valid["prediction_shift_pct"],
    valid["recall"],
    1
)


x_line = np.linspace(
    valid["prediction_shift_pct"].min(),
    valid["prediction_shift_pct"].max(),
    100
)


y_line = (
    coef[0] * x_line
    + coef[1]
)


ax.plot(
    x_line,
    y_line,
    linestyle="--",
    linewidth=1.2
)


ax.set_title(
    "Prediction Shift vs Model Recall"
)

ax.set_xlabel(
    "Prediction Distribution Shift (%)"
)

ax.set_ylabel(
    "Recall"
)

ax.grid(alpha=0.25)


ax.text(
    0.02,
    0.04,
    f"Pearson r = {pearson_r:.3f}\n"
    f"p = {pearson_p:.4g}",
    transform=ax.transAxes,
    bbox=dict(
        facecolor="white",
        alpha=0.8
    ),
)


plt.tight_layout()


fig.savefig(
    RESULTS / "step13_prediction_shift_vs_recall.png",
    dpi=300,
    bbox_inches="tight",
)


plt.close(fig)


# ============================================================
# FIGURE 5
# Lead-Lag Analysis
#
# Signal at month t
#        ↓
# Recall at month t+1
# ============================================================

signals["next_date"] = signals["date"].shift(-1)

signals["next_recall"] = signals["recall"].shift(-1)


# Expected next calendar month
signals["expected_next_date"] = (
    signals["date"]
    + pd.DateOffset(months=1)
)


# Keep ONLY actual consecutive months.
lead_df = signals[
    signals["next_date"]
    == signals["expected_next_date"]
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


lead_results = []


for signal_col, label in [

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
]:

    x = lead_df[signal_col]

    y = lead_df["next_recall"]


    pearson_r, pearson_p = pearsonr(
        x,
        y
    )


    spearman_r, spearman_p = spearmanr(
        x,
        y
    )


    lead_results.append(
        {
            "signal": label,

            "pearson": pearson_r,

            "pearson_p": pearson_p,

            "spearman": spearman_r,

            "spearman_p": spearman_p,

            "observations": len(lead_df),
        }
    )


lead_results = pd.DataFrame(
    lead_results
)


# Save numerical results
lead_results.to_csv(
    RESULTS / "step14_lead_lag_results.csv",
    index=False
)


# Plot correlations
fig, ax = plt.subplots(
    figsize=(10, 6)
)


x = np.arange(
    len(lead_results)
)

width = 0.36


ax.bar(
    x - width / 2,
    lead_results["pearson"],
    width,
    label="Pearson",
)


ax.bar(
    x + width / 2,
    lead_results["spearman"],
    width,
    label="Spearman",
)


ax.axhline(
    0,
    linewidth=0.9
)


ax.set_xticks(x)

ax.set_xticklabels(
    lead_results["signal"]
)


ax.set_ylabel(
    "Correlation with Next-Month Recall"
)


ax.set_title(
    "Lead-Lag Analysis: Health Signals at t vs Recall at t+1"
)


ax.grid(
    axis="y",
    alpha=0.25
)


ax.legend()


plt.tight_layout()


fig.savefig(
    RESULTS / "step14_lead_lag_next_recall.png",
    dpi=300,
    bbox_inches="tight",
)


plt.close(fig)


# ============================================================
# FIGURE 6
# Health Score / Warning Timeline
# ============================================================

if not HEALTH_FILE.exists():

    raise FileNotFoundError(
        f"Missing: {HEALTH_FILE}"
    )


health = pd.read_csv(
    HEALTH_FILE
)


if "date" not in health.columns:

    health["date"] = pd.to_datetime(
        health["month"]
    )

else:

    health["date"] = pd.to_datetime(
        health["date"]
    )


health = health.sort_values(
    "date"
).reset_index(drop=True)


fig, ax = plt.subplots(
    figsize=(14, 6)
)


# Plot each year separately.
for year, part in health.groupby(
    health["date"].dt.year,
    sort=True
):

    ax.plot(
        part["date"],
        part["health_score"],
        marker="o",
        linewidth=1.5,
        label=str(year),
    )


# ------------------------------------------------------------
# Health-state boundaries
# ------------------------------------------------------------

if "health_state" in health.columns:

    warning_values = health.loc[
        health["health_state"] == "Warning",
        "health_score"
    ]


    failure_values = health.loc[
        health["health_state"]
        == "Possible Model Failure",
        "health_score"
    ]


    if len(warning_values) > 0:

        q50 = warning_values.min()

        ax.axhline(
            q50,
            linestyle="--",
            linewidth=1,
            label="Healthy/Warning boundary"
        )


    if len(failure_values) > 0:

        q75 = failure_values.min()

        ax.axhline(
            q75,
            linestyle="--",
            linewidth=1,
            label="Warning/Possible Failure boundary"
        )


# ============================================================
# Boolean conversion helper
# ============================================================

def as_bool(series):

    if series.dtype == bool:

        return series

    return (
        series
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(
            [
                "true",
                "1",
                "yes",
                "y"
            ]
        )
    )


# ============================================================
# Mark degradation months
# ============================================================

if "performance_degraded" in health.columns:

    degraded = health[
        as_bool(
            health["performance_degraded"]
        )
    ]


    if len(degraded) > 0:

        ax.scatter(
            degraded["date"],
            degraded["health_score"],
            marker="x",
            s=65,
            linewidths=2,
            label="Observed degradation",
        )


# ============================================================
# Mark warning months
# ============================================================

if "warning_or_worse" in health.columns:

    warnings = health[
        as_bool(
            health["warning_or_worse"]
        )
    ]


    if len(warnings) > 0:

        ax.scatter(
            warnings["date"],
            warnings["health_score"],
            marker="o",
            facecolors="none",
            s=80,
            linewidths=1.5,
            label="Warning or worse",
        )


ax.set_title(
    "Model Health Score and Warning States Over Time"
)

ax.set_xlabel(
    "Time"
)

ax.set_ylabel(
    "Health Score"
)

ax.grid(alpha=0.25)

ax.legend(
    ncol=2
)


fig.autofmt_xdate()

plt.tight_layout()


fig.savefig(
    RESULTS / "step14_health_score_warning_timeline.png",
    dpi=300,
    bbox_inches="tight",
)


plt.close(fig)


# ============================================================
# FINAL CONSOLE OUTPUT
# ============================================================

print("=" * 70)

print(
    "FINAL VISUALIZATIONS CREATED"
)

print("=" * 70)


print("\nGap-aware plots:")

print(
    "  results/step13_recall_over_time.png"
)

print(
    "  results/step13_health_signals_over_time.png"
)


print("\nScatter plots:")

print(
    "  results/step13_feature_drift_vs_recall.png"
)

print(
    "  results/step13_prediction_shift_vs_recall.png"
)


print("\nNew analysis:")

print(
    "  results/step14_lead_lag_next_recall.png"
)

print(
    "  results/step14_health_score_warning_timeline.png"
)

print(
    "  results/step14_lead_lag_results.csv"
)


print("\nLead-Lag Results:")

print(
    lead_results.to_string(
        index=False
    )
)


print("\nDone.")