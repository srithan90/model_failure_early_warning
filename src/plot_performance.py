import pandas as pd
import matplotlib.pyplot as plt

# Load monthly 2014 performance
df = pd.read_csv("results/combined_signals_2014.csv")

# 2013 baseline performance
baseline_f1 = 0.9759
baseline_recall = 0.9758

# Create plot
plt.figure(figsize=(10, 6))

plt.plot(
    df["month"],
    df["f1"],
    marker="o",
    label="2014 Monthly F1"
)

plt.plot(
    df["month"],
    df["recall"],
    marker="o",
    label="2014 Monthly Recall"
)

plt.axhline(
    baseline_f1,
    linestyle="--",
    label="2013 F1 Baseline"
)

plt.axhline(
    baseline_recall,
    linestyle=":",
    label="2013 Recall Baseline"
)

plt.xlabel("Month")
plt.ylabel("Performance")
plt.title("Model Performance During 2014 Deployment")
plt.xticks(rotation=45)
plt.ylim(0.7, 1.0)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save
plt.savefig(
    "results/performance_degradation_2014.png",
    dpi=300
)

plt.show()

print("Saved:")
print("results/performance_degradation_2014.png")