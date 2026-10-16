import pandas as pd

# Load the monthly signal data
df = pd.read_csv("results/combined_signals_2014.csv")

# 2013 healthy reference values
reference_confidence = 0.9495
reference_entropy = 0.1923
reference_ks = 0.000535
reference_prediction_shift = 0.0

# Practical deviation scales
confidence_scale = 0.05
entropy_scale = 0.20
ks_scale = 0.01
prediction_scale = 10.0

# Calculate normalized signal deviations
df["confidence_signal"] = (
    (reference_confidence - df["mean_confidence"])
    / confidence_scale
).clip(lower=0)

df["entropy_signal"] = (
    (df["mean_entropy"] - reference_entropy)
    / entropy_scale
).clip(lower=0)

df["drift_signal"] = (
    (df["mean_ks"] - reference_ks)
    / ks_scale
).clip(lower=0)

df["prediction_signal"] = (
    df["malware_distribution_shift_pct"]
    / prediction_scale
).clip(lower=0)

# Cap signals
signal_columns = [
    "confidence_signal",
    "entropy_signal",
    "drift_signal",
    "prediction_signal"
]

for column in signal_columns:
    df[column] = df[column].clip(upper=3)

# Define degradation event
baseline_recall = 0.9758
degradation_threshold = baseline_recall - 0.10

df["degradation_event"] = (
    df["recall"] < degradation_threshold
)

# A signal is considered strongly abnormal when
# its normalized deviation reaches 1
for column in signal_columns:
    df[column + "_abnormal"] = df[column] >= 1.0

# Count how many signals agree
df["signals_agreeing"] = sum(
    df[column + "_abnormal"]
    for column in signal_columns
)

print("\nSIGNAL ABLATION / AGREEMENT ANALYSIS")
print("=" * 100)

result = df[
    [
        "month",
        "f1",
        "recall",
        "degradation_event",
        "confidence_signal",
        "entropy_signal",
        "drift_signal",
        "prediction_signal",
        "signals_agreeing"
    ]
]

print(result.to_string(index=False))

print("\n")
print("=" * 70)
print("DEGRADATION VS NON-DEGRADATION")
print("=" * 70)

for column in signal_columns:
    abnormal_column = column + "_abnormal"

    degradation_rate = (
        df.loc[df["degradation_event"], abnormal_column].mean()
    )

    non_degradation_rate = (
        df.loc[~df["degradation_event"], abnormal_column].mean()
    )

    print(f"\n{column}")
    print(f"  Degradation months abnormal     : {degradation_rate:.2%}")
    print(f"  Non-degradation months abnormal : {non_degradation_rate:.2%}")

# Test combined agreement rules
print("\n")
print("=" * 70)
print("COMBINED SIGNAL AGREEMENT")
print("=" * 70)

for required_signals in [1, 2, 3, 4]:

    warning = df["signals_agreeing"] >= required_signals

    degradation_months = df["degradation_event"].sum()

    detected = (
        warning & df["degradation_event"]
    ).sum()

    false_warnings = (
        warning & ~df["degradation_event"]
    ).sum()

    detection_rate = (
        detected / degradation_months
        if degradation_months > 0
        else 0
    )

    non_degradation_months = (~df["degradation_event"]).sum()

    false_warning_rate = (
        false_warnings / non_degradation_months
        if non_degradation_months > 0
        else 0
    )

    print(
        f"\nAt least {required_signals} signal(s) abnormal:"
    )
    print(f"  Detection rate     : {detection_rate:.2%}")
    print(f"  False warning rate : {false_warning_rate:.2%}")

# Save
result.to_csv(
    "results/signal_ablation_2014.csv",
    index=False
)

print("\nSaved:")
print("results/signal_ablation_2014.csv")