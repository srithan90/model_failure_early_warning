import pandas as pd
import matplotlib.pyplot as plt

INPUT = "results/step11_warning_evaluation.csv"

df = pd.read_csv(INPUT)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date")


# ============================================================
# 1. RECALL OVER TIME
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    df["date"],
    df["recall"],
    marker="o"
)

plt.axhline(
    0.9259,
    linestyle="--",
    label="2016 Reference Recall"
)

plt.xlabel("Time")
plt.ylabel("Recall")
plt.title("Frozen Model Recall Over Time")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "results/step13_recall_over_time.png",
    dpi=300
)

plt.close()


# ============================================================
# 2. FEATURE DRIFT vs RECALL
# ============================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    df["mean_ks"],
    df["recall"]
)

plt.xlabel("Mean KS Feature Drift")
plt.ylabel("Recall")
plt.title("Feature Drift vs Model Recall")

plt.tight_layout()

plt.savefig(
    "results/step13_feature_drift_vs_recall.png",
    dpi=300
)

plt.close()


# ============================================================
# 3. PREDICTION SHIFT vs RECALL
# ============================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    df["prediction_shift_pct"],
    df["recall"]
)

plt.xlabel("Prediction Shift (%)")
plt.ylabel("Recall")
plt.title("Prediction Shift vs Model Recall")

plt.tight_layout()

plt.savefig(
    "results/step13_prediction_shift_vs_recall.png",
    dpi=300
)

plt.close()


# ============================================================
# 4. HEALTH SIGNALS OVER TIME
# ============================================================

fig, axes = plt.subplots(
    4,
    1,
    figsize=(12, 12),
    sharex=True
)

axes[0].plot(
    df["date"],
    df["mean_confidence"]
)

axes[0].set_ylabel("Confidence")
axes[0].set_title("Model Health Signals Over Time")


axes[1].plot(
    df["date"],
    df["mean_entropy"]
)

axes[1].set_ylabel("Entropy")


axes[2].plot(
    df["date"],
    df["mean_ks"]
)

axes[2].set_ylabel("Mean KS")


axes[3].plot(
    df["date"],
    df["prediction_shift_pct"]
)

axes[3].set_ylabel("Prediction Shift %")
axes[3].set_xlabel("Time")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    "results/step13_health_signals_over_time.png",
    dpi=300
)

plt.close()


print("\nFINAL PLOTS CREATED")
print("=" * 60)

print("1. results/step13_recall_over_time.png")
print("2. results/step13_feature_drift_vs_recall.png")
print("3. results/step13_prediction_shift_vs_recall.png")
print("4. results/step13_health_signals_over_time.png")