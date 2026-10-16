import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

INPUT = "results/step11_warning_evaluation.csv"

df = pd.read_csv(INPUT)

# Independent test period
test = df[
    df["year"].isin([2023, 2024])
].copy()

actual = test["future_recall_drop_10pp"].astype(int)
predicted = test["warning"].astype(int)

tn, fp, fn, tp = confusion_matrix(
    actual,
    predicted,
    labels=[0, 1]
).ravel()

precision = precision_score(
    actual,
    predicted,
    zero_division=0
)

recall = recall_score(
    actual,
    predicted,
    zero_division=0
)

f1 = f1_score(
    actual,
    predicted,
    zero_division=0
)

false_alarm_rate = (
    fp / (fp + tn)
    if (fp + tn) > 0
    else 0
)

print("\nWARNING SYSTEM METRICS")
print("=" * 60)

print("True Positives :", tp)
print("False Positives:", fp)
print("True Negatives :", tn)
print("False Negatives:", fn)

print("\nPrecision       :", precision)
print("Recall          :", recall)
print("F1-score        :", f1)
print("False Alarm Rate:", false_alarm_rate)

print("\nTest observations:", len(test))