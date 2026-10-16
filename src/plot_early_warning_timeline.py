import pandas as pd
import matplotlib.pyplot as plt

# Load final early-warning results
df = pd.read_csv("results/final_early_warning_test.csv")

# Create numeric positions
x = range(len(df))

fig, ax = plt.subplots(figsize=(12, 6))

# Plot next-month recall
ax.plot(
    x,
    df["next_recall"],
    marker="o",
    linewidth=2,
    label="Next-Month Recall"
)

# Plot degradation threshold
degradation_threshold = 0.8758

ax.axhline(
    degradation_threshold,
    linestyle="--",
    linewidth=1.5,
    label="Degradation Threshold"
)

# Mark warnings
for i, row in df.iterrows():

    if row["warning_now"]:
        ax.scatter(
            i,
            row["next_recall"],
            marker="^",
            s=120,
            label="Warning" if i == 0 else ""
        )

# Mark correctly detected degradation
for i, row in df.iterrows():

    if row["early_warning_detected"]:
        ax.scatter(
            i,
            row["next_recall"],
            marker="*",
            s=180,
            label="Correct Early Warning" if i == 0 else ""
        )

ax.set_xticks(list(x))
ax.set_xticklabels(df["month"])

ax.set_xlabel("Warning Month")
ax.set_ylabel("Next-Month Recall")
ax.set_title("One-Month-Ahead Early Warning of Model Performance Degradation")

ax.set_ylim(0.70, 1.00)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/early_warning_timeline.png",
    dpi=300
)

plt.show()

print("Saved:")
print("results/early_warning_timeline.png")