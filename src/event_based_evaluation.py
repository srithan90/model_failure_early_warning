import pandas as pd

# Load early-warning results
df = pd.read_csv("results/early_warning_analysis_2014.csv")

# 2013 baseline recall
baseline_recall = 0.9758

# Define degradation event:
# recall falls by at least 10 percentage points
degradation_threshold = baseline_recall - 0.10

# Define warning threshold
warning_threshold = 0.75

# Mark degradation events
df["degradation_event"] = (
    df["recall"] < degradation_threshold
)

# Mark warning state
df["warning_signal"] = (
    df["warning_score"] >= warning_threshold
)

# Previous month's warning
df["previous_warning"] = (
    df["warning_signal"].shift(1).fillna(False)
)

# Whether the degradation event was preceded by a warning
df["early_warning_detected"] = (
    df["degradation_event"] &
    df["previous_warning"]
)

print("\nEVENT-BASED EARLY WARNING EVALUATION")
print("=" * 90)

print(f"\n2013 baseline recall       : {baseline_recall:.4f}")
print(f"Degradation threshold     : {degradation_threshold:.4f}")
print(f"Warning score threshold   : {warning_threshold:.2f}")

print("\nMonthly results:")
print("-" * 90)

result = df[
    [
        "month",
        "recall",
        "warning_score",
        "warning_signal",
        "degradation_event",
        "previous_warning",
        "early_warning_detected"
    ]
]

print(result.to_string(index=False))

# Event statistics
total_events = df["degradation_event"].sum()
detected_events = df["early_warning_detected"].sum()

if total_events > 0:
    detection_rate = detected_events / total_events
else:
    detection_rate = 0

# False warnings:
# warning signal when there is no degradation event in that month
false_warnings = (
    df["warning_signal"] &
    ~df["degradation_event"]
).sum()

non_event_months = (~df["degradation_event"]).sum()

if non_event_months > 0:
    false_warning_rate = false_warnings / non_event_months
else:
    false_warning_rate = 0

print("\nSUMMARY")
print("=" * 50)

print(f"Total degradation events : {total_events}")
print(f"Events preceded by warning: {detected_events}")
print(f"Early-warning detection rate: {detection_rate:.2%}")
print(f"False warning months     : {false_warnings}")
print(f"False warning rate       : {false_warning_rate:.2%}")

# Save
result.to_csv(
    "results/event_based_evaluation_2014.csv",
    index=False
)

print("\nSaved:")
print("results/event_based_evaluation_2014.csv")