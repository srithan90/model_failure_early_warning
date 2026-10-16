import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score


# ============================================================
# CALIBRATED HEALTH / RISK SCORE
# LAMDA Random Forest
#
# Calibration period: 2017-2019
# Final test period: 2023-2024
#
# Event definition:
# Next-month Recall decreases by >= 10 percentage points
#
# IMPORTANT:
# Final 2023-2024 data is NOT used to choose the threshold.
# ============================================================


# ------------------------------------------------------------
# 1. LOAD DEVELOPMENT DATA
# ------------------------------------------------------------

dev = pd.read_csv("results/development_signals.csv")

dev["date"] = pd.to_datetime(dev["month"])
dev = dev.sort_values("date").reset_index(drop=True)

# Next-month recall
dev["next_recall"] = dev["recall"].shift(-1)

# Future degradation event
dev["future_drop"] = dev["recall"] - dev["next_recall"]
dev["future_event"] = dev["future_drop"] >= 0.10

# Last row has no next month
dev = dev.iloc[:-1].copy()


# ------------------------------------------------------------
# 2. DEFINE SIGNALS
# ------------------------------------------------------------

SIGNALS = [
    "mean_confidence",
    "mean_entropy",
    "mean_ks",
    "prediction_distribution_shift"
]


# ------------------------------------------------------------
# 3. CALIBRATION SCORE
#
# Convert every signal into a 0-1 risk percentile.
#
# Confidence:
#   lower confidence = higher risk
#
# Entropy:
#   higher entropy = higher risk
#
# Feature drift:
#   higher KS = higher risk
#
# Prediction shift:
#   higher shift = higher risk
# ------------------------------------------------------------

calibration = dev.copy()

risk_columns = []

for signal in SIGNALS:

    values = calibration[signal].values

    if signal == "mean_confidence":
        # Low confidence = high risk
        risk = np.array([
            np.mean(values >= x)
            for x in values
        ])

    else:
        # High value = high risk
        risk = np.array([
            np.mean(values <= x)
            for x in values
        ])

    column_name = signal + "_risk"
    calibration[column_name] = risk
    risk_columns.append(column_name)


# Combined calibrated risk score
calibration["health_risk_score"] = calibration[risk_columns].mean(axis=1)


# ------------------------------------------------------------
# 4. CHOOSE THRESHOLD USING CALIBRATION DATA ONLY
#
# 75th percentile = stricter warning threshold.
# This threshold is fixed BEFORE final testing.
# ------------------------------------------------------------

risk_threshold = calibration["health_risk_score"].quantile(0.75)

calibration["warning"] = (
    calibration["health_risk_score"] >= risk_threshold
)


# ------------------------------------------------------------
# 5. CALIBRATION PERFORMANCE
# ------------------------------------------------------------

y_true_cal = calibration["future_event"].astype(int)
y_pred_cal = calibration["warning"].astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_true_cal,
    y_pred_cal,
    labels=[0, 1]
).ravel()

cal_precision = precision_score(
    y_true_cal,
    y_pred_cal,
    zero_division=0
)

cal_recall = recall_score(
    y_true_cal,
    y_pred_cal,
    zero_division=0
)

cal_f1 = f1_score(
    y_true_cal,
    y_pred_cal,
    zero_division=0
)

cal_far = fp / (fp + tn) if (fp + tn) > 0 else 0


# ------------------------------------------------------------
# 6. LOAD FINAL LAMDA RF MONITORING DATA
# ------------------------------------------------------------

final = pd.read_csv("results/multi_year_health_signals.csv")

# Match the final monitoring column name to the development-data name
final["prediction_distribution_shift"] = final["prediction_shift_pct"]

final["date"] = pd.to_datetime(final["month"])
final = final.sort_values("date").reset_index(drop=True)

# Keep final test period only
final = final[
    final["date"].dt.year.isin([2023, 2024])
].copy()

# Next-month recall
final["next_recall"] = final["recall"].shift(-1)

# Future degradation event
final["future_drop"] = final["recall"] - final["next_recall"]
final["future_event"] = final["future_drop"] >= 0.10

# Remove final month because it has no next-month observation
final = final.dropna(subset=["next_recall"]).copy()


# ------------------------------------------------------------
# 7. APPLY CALIBRATION TRANSFORM TO FINAL TEST
#
# IMPORTANT:
# Percentile reference values come ONLY from 2017-2019.
# Final test does not influence the calibration.
# ------------------------------------------------------------

for signal in SIGNALS:

    values = calibration[signal].values

    if signal == "mean_confidence":

        risk = np.array([
            np.mean(values >= x)
            for x in final[signal]
        ])

    else:

        risk = np.array([
            np.mean(values <= x)
            for x in final[signal]
        ])

    final[signal + "_risk"] = risk


# Combined calibrated risk score
final["health_risk_score"] = final[risk_columns].mean(axis=1)


# ------------------------------------------------------------
# 8. FINAL WARNING
# ------------------------------------------------------------

final["warning"] = (
    final["health_risk_score"] >= risk_threshold
)


# ------------------------------------------------------------
# 9. FINAL TEST METRICS
# ------------------------------------------------------------

y_true = final["future_event"].astype(int)
y_pred = final["warning"].astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

far = fp / (fp + tn) if (fp + tn) > 0 else 0


# ------------------------------------------------------------
# 10. SAVE DETAILED RESULTS
# ------------------------------------------------------------

output_columns = [
    "date",
    "recall",
    "next_recall",
    "future_drop",
    "future_event",
    "mean_confidence_risk",
    "mean_entropy_risk",
    "mean_ks_risk",
    "prediction_distribution_shift_risk",
    "health_risk_score",
    "warning"
]

final[output_columns].to_csv(
    "results/calibrated_health_warning_details.csv",
    index=False
)


# ------------------------------------------------------------
# 11. SAVE SUMMARY
# ------------------------------------------------------------

summary = pd.DataFrame([{
    "calibration_observations": len(calibration),
    "calibration_events": int(y_true_cal.sum()),
    "risk_threshold": risk_threshold,

    "test_observations": len(final),
    "test_events": int(y_true.sum()),

    "true_positive": int(tp),
    "false_positive": int(fp),
    "true_negative": int(tn),
    "false_negative": int(fn),

    "precision": precision,
    "recall": recall,
    "f1": f1,
    "false_alarm_rate": far
}])

summary.to_csv(
    "results/calibrated_health_warning_summary.csv",
    index=False
)


# ------------------------------------------------------------
# 12. PRINT RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CALIBRATED HEALTH / RISK SCORE")
print("=" * 70)

print("\nCALIBRATION PERIOD: 2017-2019")
print(f"Observations: {len(calibration)}")
print(f"Events:       {int(y_true_cal.sum())}")
print(f"Threshold:    {risk_threshold:.4f}")

print("\nCalibration performance:")
print(f"TP: {tp if False else int(((y_true_cal == 1) & (y_pred_cal == 1)).sum())}")
print(f"FP: {int(((y_true_cal == 0) & (y_pred_cal == 1)).sum())}")
print(f"FN: {int(((y_true_cal == 1) & (y_pred_cal == 0)).sum())}")
print(f"TN: {int(((y_true_cal == 0) & (y_pred_cal == 0)).sum())}")
print(f"Precision: {cal_precision:.4f}")
print(f"Recall:    {cal_recall:.4f}")
print(f"F1:        {cal_f1:.4f}")
print(f"FAR:       {cal_far:.4f}")

print("\n" + "-" * 70)

print("\nFINAL TEST PERIOD: 2023-2024")
print(f"Observations: {len(final)}")
print(f"Events:       {int(y_true.sum())}")

print("\nFINAL TEST PERFORMANCE:")
print(f"TP: {tp}")
print(f"FP: {fp}")
print(f"FN: {fn}")
print(f"TN: {tn}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1:        {f1:.4f}")
print(f"FAR:       {far:.4f}")

print("\n" + "-" * 70)

print("\nFINAL MONTHLY SCORES:")
print(
    final[
        [
            "date",
            "health_risk_score",
            "future_event",
            "warning"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 70)
print("FILES SAVED")
print("=" * 70)
print("results/calibrated_health_warning_details.csv")
print("results/calibrated_health_warning_summary.csv")
print("=" * 70)