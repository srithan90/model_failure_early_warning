import os
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PERFORMANCE_FILE = "results/later_year_performance.csv"
SIGNAL_FILE = "results/final_health_score_monthly.csv"

OUTPUT_DIR = "results/final_figures"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("CREATING FINAL PROJECT FIGURES")
print("=" * 70)

performance = pd.read_csv(PERFORMANCE_FILE)

signals = pd.read_csv(SIGNAL_FILE)

signals["date"] = pd.to_datetime(signals["date"])

signals = signals.sort_values("date").reset_index(drop=True)

print("\nPerformance rows:", len(performance))
print("Signal rows:", len(signals))


# ============================================================
# FIGURE 1
# FROZEN MODEL PERFORMANCE ACROSS YEARS
# ============================================================

print("\nCreating Figure 1...")

plt.figure(figsize=(10, 6))

plt.plot(
    performance["year"],
    performance["recall"] * 100,
    marker="o",
    label="Recall"
)

plt.plot(
    performance["year"],
    performance["f1"] * 100,
    marker="o",
    label="F1"
)

plt.xlabel("Deployment Year")

plt.ylabel("Performance (%)")

plt.title(
    "Frozen Model Performance Across Deployment Years"
)

plt.ylim(0, 100)

plt.grid(True, alpha=0.3)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "figure1_frozen_model_performance.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 2
# FEATURE DRIFT VS RECALL
# ============================================================

print("Creating Figure 2...")

plt.figure(figsize=(9, 6))

plt.scatter(
    signals["mean_ks"],
    signals["recall"] * 100
)

plt.xlabel(
    "Feature Drift (Mean KS Statistic)"
)

plt.ylabel(
    "Observed Recall (%)"
)

plt.title(
    "Feature Distribution Drift vs Model Recall"
)

plt.grid(True, alpha=0.3)

correlation = signals[
    "mean_ks"
].corr(
    signals["recall"]
)

plt.text(
    0.05,
    0.05,
    f"Pearson correlation = {correlation:.3f}",
    transform=plt.gca().transAxes
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "figure2_feature_drift_vs_recall.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 3
# PREDICTION SHIFT VS RECALL
# ============================================================

print("Creating Figure 3...")

plt.figure(figsize=(9, 6))

plt.scatter(
    signals["prediction_shift_pct"],
    signals["recall"] * 100
)

plt.xlabel(
    "Prediction Distribution Shift (percentage points)"
)

plt.ylabel(
    "Observed Recall (%)"
)

plt.title(
    "Prediction Distribution Shift vs Model Recall"
)

plt.grid(True, alpha=0.3)

correlation = signals[
    "prediction_shift_pct"
].corr(
    signals["recall"]
)

plt.text(
    0.05,
    0.05,
    f"Pearson correlation = {correlation:.3f}",
    transform=plt.gca().transAxes
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "figure3_prediction_shift_vs_recall.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 4
# FEATURE DRIFT AT MONTH t VS FUTURE RECALL
# ============================================================

print("Creating Figure 4...")

# Future recall = recall one month later

signals["future_recall_1_month"] = (
    signals["recall"].shift(-1)
)

lead_data = signals.dropna(
    subset=[
        "mean_ks",
        "future_recall_1_month"
    ]
)

plt.figure(figsize=(9, 6))

plt.scatter(
    lead_data["mean_ks"],
    lead_data["future_recall_1_month"] * 100
)

plt.xlabel(
    "Feature Drift at Month t (Mean KS)"
)

plt.ylabel(
    "Recall at Month t+1 (%)"
)

plt.title(
    "Feature Drift vs Recall in the Following Month"
)

plt.grid(True, alpha=0.3)

correlation = lead_data[
    "mean_ks"
].corr(
    lead_data["future_recall_1_month"]
)

plt.text(
    0.05,
    0.05,
    f"Pearson correlation = {correlation:.3f}",
    transform=plt.gca().transAxes
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "figure4_feature_drift_future_recall.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FINISHED
# ============================================================

print("\n")
print("=" * 70)
print("FIGURES CREATED")
print("=" * 70)

print(
    "1. figure1_frozen_model_performance.png"
)

print(
    "2. figure2_feature_drift_vs_recall.png"
)

print(
    "3. figure3_prediction_shift_vs_recall.png"
)

print(
    "4. figure4_feature_drift_future_recall.png"
)

print("\nLocation:")
print(OUTPUT_DIR)

print("\nAll figures created successfully.")