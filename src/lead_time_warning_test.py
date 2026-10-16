import pandas as pd
from pathlib import Path

INPUT_FILE = Path("results/final_health_score_monthly.csv")
OUTPUT_FILE = Path("results/lead_time_warning_results.csv")

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# --------------------------------------------------
# Define future deterioration
# --------------------------------------------------

df["next_recall"] = df["recall"].shift(-1)

df["future_drop_10pp"] = (
    (df["recall"] - df["next_recall"]) >= 0.10
)

# --------------------------------------------------
# Check whether the CURRENT month is already
# in a warning/high-risk state.
# --------------------------------------------------

df["warning_now"] = df["health_state"].isin(
    ["Warning-range", "High-risk-range"]
)

# --------------------------------------------------
# For each month, check whether the NEXT month
# has a >=10 percentage-point recall drop.
# --------------------------------------------------

events = df[df["future_drop_10pp"] == True].copy()

# The warning is successful if the current month
# is already in warning/high-risk range.

events["warning_before_drop"] = (
    events["warning_now"]
)

# --------------------------------------------------
# Save event-level results
# --------------------------------------------------

events[
    [
        "date",
        "recall",
        "next_recall",
        "health_score",
        "health_state",
        "warning_before_drop",
    ]
].to_csv(
    OUTPUT_FILE,
    index=False
)

# --------------------------------------------------
# Results
# --------------------------------------------------

total_events = len(events)

warnings = events["warning_before_drop"].sum()

print("=" * 60)
print("LEAD-TIME WARNING ANALYSIS")
print("=" * 60)

print(f"\nFuture deterioration events: {total_events}")

print(
    f"Events with warning already present: "
    f"{warnings}"
)

if total_events > 0:
    print(
        f"Lead-time detection rate: "
        f"{warnings / total_events * 100:.2f}%"
    )

print("\nEvent details:")
print(
    events[
        [
            "date",
            "recall",
            "next_recall",
            "health_score",
            "health_state",
            "warning_before_drop",
        ]
    ].to_string(index=False)
)

print(f"\nSaved to: {OUTPUT_FILE}")