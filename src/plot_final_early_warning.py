import pandas as pd
import matplotlib.pyplot as plt

# Load final early-warning results
df = pd.read_csv("results/final_early_warning_test.csv")

# Remove final month because it has no next-month evaluation
df = df.dropna(subset=["next_month"]).reset_index(drop=True)

# Degradation threshold
degradation_threshold = 0.8758

fig, ax = plt.subplots(figsize=(12, 6))

# Main recall line
ax.plot(
    df["month"],
    df["next_recall"],
    marker="o",
    linewidth=2,
    label="Next-Month Recall"
)

# Degradation threshold
ax.axhline(
    degradation_threshold,
    linestyle="--",
    linewidth=1.5,
    label="Degradation Threshold"
)

# Add warning markers
warning_added = False
correct_added = False
missed_added = False

for i, row in df.iterrows():

    # Warning was issued
    if row["warning_now"]:

        # Correct early warning
        if row["early_warning_detected"]:

            ax.scatter(
                i,
                row["next_recall"],
                marker="*",
                s=220,
                label="Correct Early Warning"
                if not correct_added else ""
            )

            correct_added = True

        # Warning but no degradation
        else:

            ax.scatter(
                i,
                row["next_recall"],
                marker="^",
                s=140,
                label="False Warning"
                if not warning_added else ""
            )

            warning_added = True

    # Degradation occurred without warning
    elif row["next_degradation"]:

        ax.scatter(
            i,
            row["next_recall"],
            marker="X",
            s=150,
            label="Missed Degradation"
            if not missed_added else ""
        )

        missed_added = True

# Labels
ax.set_xticks(range(len(df)))
ax.set_xticklabels(df["month"])

ax.set_xlabel("Warning Month")
ax.set_ylabel("Next-Month Recall")

ax.set_title(
    "One-Month-Ahead Early Warning of Model Performance Degradation"
)

ax.set_ylim(0.70, 1.00)

ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()

# Save final figure
plt.savefig(
    "results/final_early_warning_timeline.png",
    dpi=300
)

plt.show()

print("Saved:")
print("results/final_early_warning_timeline.png")