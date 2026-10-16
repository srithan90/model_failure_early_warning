import pandas as pd
from pathlib import Path

# -----------------------------
# Settings
# -----------------------------

REFERENCE_RECALL = 0.9259
DEGRADATION_DROP = 0.10

DEGRADATION_THRESHOLD = (
    REFERENCE_RECALL - DEGRADATION_DROP
)

MIN_POSITIVE_SAMPLES = 30

YEARS = [2017, 2018]

# -----------------------------
# Load health-signal results
# -----------------------------

signals_path = Path(
    "results/multi_year_health_signals.csv"
)

df = pd.read_csv(signals_path)

# -----------------------------
# Add positive-sample counts
# -----------------------------

positive_counts = []

for month in df["month"].astype(str):

    year = month[:4]

    if int(year) in YEARS:

        file_path = Path(
            f"data/{year}/{year}_test.parquet"
        )

        month_df = pd.read_parquet(
            file_path,
            columns=["year_month", "label"]
        )

        count = (
            month_df[
                month_df["year_month"].astype(str) == month
            ]["label"]
            .sum()
        )

        positive_counts.append(int(count))

    else:
        positive_counts.append(0)

df["positive_samples"] = positive_counts

# -----------------------------
# Keep development years only
# -----------------------------

df = df[
    df["month"].astype(str).str[:4].astype(int).isin(YEARS)
].copy()

# -----------------------------
# Identify valid months
# -----------------------------

df["eligible"] = (
    df["positive_samples"] >= MIN_POSITIVE_SAMPLES
)

# -----------------------------
# Identify degradation
# -----------------------------

df["degradation"] = (
    df["eligible"]
    & (df["recall"] < DEGRADATION_THRESHOLD)
)

# -----------------------------
# Display results
# -----------------------------

print("\nDEGRADATION DEFINITION")
print("-----------------------------")
print(f"Reference recall      : {REFERENCE_RECALL:.4f}")
print(f"Degradation threshold : {DEGRADATION_THRESHOLD:.4f}")
print(f"Minimum positive data : {MIN_POSITIVE_SAMPLES}")

print("\n2017–2018 MONTHLY RESULTS")
print("-----------------------------")

display_columns = [
    "month",
    "samples",
    "positive_samples",
    "recall",
    "f1",
    "eligible",
    "degradation"
]

print(
    df[display_columns].to_string(index=False)
)

# -----------------------------
# Summary
# -----------------------------

eligible_df = df[df["eligible"]]

degradation_df = eligible_df[
    eligible_df["degradation"]
]

print("\nSUMMARY")
print("-----------------------------")

print(
    "Eligible months:",
    len(eligible_df)
)

print(
    "Degradation months:",
    len(degradation_df)
)

print("\nDegradation months:")

if len(degradation_df) > 0:
    print(
        degradation_df[
            [
                "month",
                "positive_samples",
                "recall",
                "f1"
            ]
        ].to_string(index=False)
    )
else:
    print("None")

# -----------------------------
# Save
# -----------------------------

Path("results").mkdir(exist_ok=True)

df.to_csv(
    "results/development_degradation.csv",
    index=False
)

print("\nSaved:")
print("results/development_degradation.csv")