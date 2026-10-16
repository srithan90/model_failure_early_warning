import pandas as pd

# Load signal analysis
df = pd.read_csv("results/signal_ablation_2014.csv")

# Sort chronologically
df = df.sort_values("month").reset_index(drop=True)

# Degradation threshold based on 2013 baseline recall
baseline_recall = 0.9758
degradation_threshold = baseline_recall - 0.10

# Current-month warning:
# at least 2 abnormal signals
df["warning_now"] = df["signals_agreeing"] >= 2

# Move next month's performance into the current row
df["next_month"] = df["month"].shift(-1)
df["next_recall"] = df["recall"].shift(-1)
df["next_f1"] = df["f1"].shift(-1)

# Define whether NEXT month experiences degradation
df["next_degradation"] = (
    df["next_recall"] < degradation_threshold
)

# Did our warning correctly anticipate next-month degradation?
df["early_warning_detected"] = (
    df["warning_now"] &
    df["next_degradation"]
)

# Remove final month because it has no next month
evaluation = df.dropna(
    subset=["next_month", "next_recall"]
).copy()

print("\nFINAL EARLY-WARNING TEST")
print("=" * 100)

result = evaluation[
    [
        "month",
        "warning_now",
        "signals_agreeing",
        "next_month",
        "next_recall",
        "next_f1",
        "next_degradation",
        "early_warning_detected"
    ]
]

print(result.to_string(index=False))

# Calculate statistics
total_degradation = evaluation["next_degradation"].sum()
detected = evaluation["early_warning_detected"].sum()

false_warnings = (
    evaluation["warning_now"] &
    ~evaluation["next_degradation"]
).sum()

non_degradation = (~evaluation["next_degradation"]).sum()

if total_degradation > 0:
    detection_rate = detected / total_degradation
else:
    detection_rate = 0

if non_degradation > 0:
    false_warning_rate = false_warnings / non_degradation
else:
    false_warning_rate = 0

print("\nSUMMARY")
print("=" * 60)

print(f"Total next-month degradation events : {total_degradation}")
print(f"Events predicted by warning        : {detected}")
print(f"Early-warning detection rate       : {detection_rate:.2%}")
print(f"False warning months               : {false_warnings}")
print(f"False-warning rate                 : {false_warning_rate:.2%}")

# Save
result.to_csv(
    "results/final_early_warning_test.csv",
    index=False
)

print("\nSaved:")
print("results/final_early_warning_test.csv")