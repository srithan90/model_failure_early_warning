import pandas as pd
import matplotlib.pyplot as plt

# Load final warning score
df = pd.read_csv("results/final_warning_score_2014.csv")

fig, ax1 = plt.subplots(figsize=(10, 6))

# Warning score
ax1.plot(
    df["month"],
    df["warning_score"],
    marker="o",
    label="Warning Score"
)

ax1.set_xlabel("Month")
ax1.set_ylabel("Warning Score")
ax1.set_ylim(0, 2.0)

# F1 on second axis
ax2 = ax1.twinx()

ax2.plot(
    df["month"],
    df["f1"],
    marker="s",
    label="F1 Score"
)

ax2.set_ylabel("F1 Score")
ax2.set_ylim(0.7, 1.0)

plt.title("Warning Score and Model Performance During 2014")

fig.tight_layout()

plt.savefig(
    "results/warning_score_vs_f1.png",
    dpi=300
)

plt.show()

print("Saved:")
print("results/warning_score_vs_f1.png")