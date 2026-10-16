from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS = Path("results")

INPUT_FILE = (
    RESULTS / "bodmas_4model_lead_lag.csv"
)

OUTPUT_CSV = (
    RESULTS / "bodmas_4model_comparison.csv"
)

OUTPUT_PLOT = (
    RESULTS / "bodmas_4model_lead_lag_comparison.png"
)


# ============================================================
# LOAD RESULTS
# ============================================================

df = pd.read_csv(INPUT_FILE)


# ============================================================
# CREATE MODEL-SIGNAL LABEL
# ============================================================

df["model_signal"] = (
    df["model"]
    + " - "
    + df["signal"]
)


# ============================================================
# SAVE CONSOLIDATED CSV
# ============================================================

df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ============================================================
# PREPARE HEATMAP DATA
# ============================================================

heatmap = df.pivot(
    index="model",
    columns="signal",
    values="spearman_r"
)


# Keep a fixed order
model_order = [
    "Random Forest",
    "Logistic Regression",
    "XGBoost",
    "LightGBM",
]

signal_order = [
    "Confidence",
    "Entropy",
    "Feature Drift",
    "Prediction Shift",
]

heatmap = heatmap.reindex(
    index=model_order,
    columns=signal_order
)


# ============================================================
# CREATE HEATMAP
# ============================================================

fig, ax = plt.subplots(
    figsize=(11, 6)
)


image = ax.imshow(
    heatmap.values,
    aspect="auto"
)


# ------------------------------------------------------------
# Axis labels
# ------------------------------------------------------------

ax.set_xticks(
    range(len(signal_order))
)

ax.set_xticklabels(
    signal_order
)


ax.set_yticks(
    range(len(model_order))
)

ax.set_yticklabels(
    model_order
)


# ------------------------------------------------------------
# Add correlation values
# ------------------------------------------------------------

for i in range(
    heatmap.shape[0]
):

    for j in range(
        heatmap.shape[1]
    ):

        value = heatmap.iloc[
            i,
            j
        ]

        ax.text(
            j,
            i,
            f"{value:.3f}",
            ha="center",
            va="center"
        )


# ------------------------------------------------------------
# Labels
# ------------------------------------------------------------

ax.set_title(
    "BODMAS: 4-Model Lead-Lag Correlation with Next-Month Recall"
)

ax.set_xlabel(
    "Health Signal"
)

ax.set_ylabel(
    "Model"
)


plt.colorbar(
    image,
    ax=ax,
    label="Spearman Correlation"
)


plt.tight_layout()


fig.savefig(
    OUTPUT_PLOT,
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 75)

print(
    "BODMAS 4-MODEL COMPARISON COMPLETED"
)

print("=" * 75)


print("\nSpearman correlations:")

print(
    heatmap.to_string(
        float_format=lambda x: f"{x:.4f}"
    )
)


print("\nSaved:")

print(
    OUTPUT_CSV
)

print(
    OUTPUT_PLOT
)