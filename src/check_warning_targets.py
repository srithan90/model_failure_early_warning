import pandas as pd
from pathlib import Path

INPUT_FILE = Path("results/final_health_score_monthly.csv")

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date").reset_index(drop=True)

# Next month's recall
df["next_recall"] = df["recall"].shift(-1)

# How much recall changes next month
df["next_recall_drop"] = df["recall"] - df["next_recall"]

# --------------------------------------------------
# Test different definitions of future deterioration
# --------------------------------------------------

df["drop_5pp"] = df["next_recall_drop"] >= 0.05
df["drop_10pp"] = df["next_recall_drop"] >= 0.10
df["drop_15pp"] = df["next_recall_drop"] >= 0.15
df["drop_20pp"] = df["next_recall_drop"] >= 0.20

print("=" * 60)
print("WARNING TARGET ANALYSIS")
print("=" * 60)

for name in [
    "drop_5pp",
    "drop_10pp",
    "drop_15pp",
    "drop_20pp",
]:

    counts = df[name].value_counts()

    print(f"\n{name}")
    print(f"  No event : {counts.get(False, 0)}")
    print(f"  Event    : {counts.get(True, 0)}")

print("\n" + "=" * 60)
print("NEXT-MONTH RECALL CHANGE")
print("=" * 60)

print(
    df[
        [
            "date",
            "recall",
            "next_recall",
            "next_recall_drop",
        ]
    ].head(20).to_string(index=False)
)