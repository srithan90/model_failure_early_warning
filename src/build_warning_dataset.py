import pandas as pd
from pathlib import Path

RESULTS_DIR = Path("results")

INPUT_FILE = RESULTS_DIR / "final_health_score_monthly.csv"
OUTPUT_FILE = RESULTS_DIR / "warning_dataset.csv"

# --------------------------------------------------
# Load existing monthly health data
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date").reset_index(drop=True)

# --------------------------------------------------
# Use the degradation labels already created
# in our previous analysis.
# --------------------------------------------------

if "degradation" not in df.columns:
    raise KeyError(
        "The file does not contain a 'degradation' column."
    )

# Make sure it is boolean
df["degradation"] = (
    df["degradation"]
    .astype(bool)
)

# --------------------------------------------------
# Create FUTURE degradation target
#
# Signals in month T
#        ↓
# Predict degradation in month T+1
# --------------------------------------------------

df["future_degradation"] = (
    df["degradation"]
    .shift(-1)
)

# --------------------------------------------------
# Observable health signals
# --------------------------------------------------

features = [
    "mean_confidence",
    "mean_entropy",
    "mean_ks",
    "prediction_shift_pp",
]

# Check that all required signals exist
for feature in features:
    if feature not in df.columns:
        raise KeyError(
            f"Missing required signal column: {feature}"
        )

# --------------------------------------------------
# Create final warning dataset
# --------------------------------------------------

result = df[
    [
        "date",
        "year",
        "month",
        *features,
        "recall",
        "f1",
        "degradation",
        "future_degradation",
    ]
].copy()

# Last month has no next month
result = result.dropna(
    subset=["future_degradation"]
)

# Convert target to integer
result["future_degradation"] = (
    result["future_degradation"]
    .astype(int)
)

# --------------------------------------------------
# Save
# --------------------------------------------------

result.to_csv(
    OUTPUT_FILE,
    index=False
)

print("=" * 60)
print("WARNING DATASET CREATED")
print("=" * 60)

print(f"Saved to: {OUTPUT_FILE}")

print("\nTotal rows:", len(result))

print("\nFuture degradation distribution:")
print(
    result["future_degradation"]
    .value_counts()
    .sort_index()
)

print("\nFirst 10 rows:")
print(
    result.head(10)
    .to_string(index=False)
)