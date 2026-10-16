from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

warning_file = RESULTS / "bodmas_4model_warning_summary.csv"
leadlag_file = RESULTS / "bodmas_4model_lead_lag.csv"

warning = pd.read_csv(warning_file)
leadlag = pd.read_csv(leadlag_file)


# ============================================================
# FIGURE 1
# 4-MODEL WARNING METRICS
# ============================================================

models = warning["model"].tolist()

x = np.arange(len(models))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 6))

ax.bar(
    x - width,
    warning["precision"],
    width,
    label="Precision"
)

ax.bar(
    x,
    warning["recall"],
    width,
    label="Recall"
)

ax.bar(
    x + width,
    warning["f1"],
    width,
    label="F1-score"
)

ax.set_title(
    "BODMAS: 4-Model Early-Warning Performance"
)

ax.set_xlabel("Model")

ax.set_ylabel("Score")

ax.set_xticks(x)

ax.set_xticklabels(models, rotation=15)

ax.set_ylim(0, 1.05)

ax.grid(
    axis="y",
    alpha=0.25
)

ax.legend()

plt.tight_layout()

fig.savefig(
    RESULTS / "bodmas_4model_warning_metrics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 2
# FALSE ALARM RATE
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    models,
    warning["false_alarm_rate"]
)

ax.set_title(
    "BODMAS: False Alarm Rate Across Models"
)

ax.set_xlabel("Model")

ax.set_ylabel("False Alarm Rate")

ax.set_ylim(0, 1.05)

ax.grid(
    axis="y",
    alpha=0.25
)

plt.xticks(rotation=15)

plt.tight_layout()

fig.savefig(
    RESULTS / "bodmas_4model_false_alarm_rate.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 3
# LEAD-LAG CORRELATION HEATMAP
# ============================================================

spearman = leadlag.pivot(
    index="model",
    columns="signal",
    values="spearman_r"
)

fig, ax = plt.subplots(
    figsize=(12, 6)
)

im = ax.imshow(
    spearman.values,
    aspect="auto"
)

ax.set_title(
    "BODMAS: 4-Model Lead-Lag Spearman Correlations"
)

ax.set_xlabel(
    "Health Signal"
)

ax.set_ylabel(
    "Model"
)

ax.set_xticks(
    np.arange(len(spearman.columns))
)

ax.set_xticklabels(
    spearman.columns,
    rotation=20
)

ax.set_yticks(
    np.arange(len(spearman.index))
)

ax.set_yticklabels(
    spearman.index
)


# Add correlation values

for i in range(
    len(spearman.index)
):

    for j in range(
        len(spearman.columns)
    ):

        value = spearman.iloc[i, j]

        ax.text(
            j,
            i,
            f"{value:.2f}",
            ha="center",
            va="center"
        )


fig.colorbar(
    im,
    ax=ax,
    label="Spearman correlation"
)

plt.tight_layout()

fig.savefig(
    RESULTS / "bodmas_4model_lead_lag_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 4
# LEAD-LAG PEARSON CORRELATIONS
# ============================================================

pearson = leadlag.pivot(
    index="model",
    columns="signal",
    values="pearson_r"
)

fig, ax = plt.subplots(
    figsize=(12, 6)
)

im = ax.imshow(
    pearson.values,
    aspect="auto"
)

ax.set_title(
    "BODMAS: 4-Model Lead-Lag Pearson Correlations"
)

ax.set_xlabel(
    "Health Signal"
)

ax.set_ylabel(
    "Model"
)

ax.set_xticks(
    np.arange(len(pearson.columns))
)

ax.set_xticklabels(
    pearson.columns,
    rotation=20
)

ax.set_yticks(
    np.arange(len(pearson.index))
)

ax.set_yticklabels(
    pearson.index
)


for i in range(
    len(pearson.index)
):

    for j in range(
        len(pearson.columns)
    ):

        value = pearson.iloc[i, j]

        ax.text(
            j,
            i,
            f"{value:.2f}",
            ha="center",
            va="center"
        )


fig.colorbar(
    im,
    ax=ax,
    label="Pearson correlation"
)

plt.tight_layout()

fig.savefig(
    RESULTS / "bodmas_4model_lead_lag_pearson_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("=" * 70)

print(
    "BODMAS 4-MODEL VISUALIZATIONS CREATED"
)

print("=" * 70)

print(
    "\nCreated:"
)

print(
    "results\\bodmas_4model_warning_metrics.png"
)

print(
    "results\\bodmas_4model_false_alarm_rate.png"
)

print(
    "results\\bodmas_4model_lead_lag_heatmap.png"
)

print(
    "results\\bodmas_4model_lead_lag_pearson_heatmap.png"
)

print("\nDone.")