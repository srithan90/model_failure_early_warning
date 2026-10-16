import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score


# ============================================================
# LAMDA — PERSISTENT 3-OF-4 WARNING
#
# Models:
#   Logistic Regression
#   XGBoost
#   LightGBM
#
# Calibration: 2017-2019
# Final test:  2023-2024
#
# Rule:
#   3 of 4 health signals abnormal
#   AND abnormal in two consecutive months
# ============================================================


MODELS = {
    "Logistic Regression":
        "results/lamda_logistic_regression_monthly_monitoring.csv",

    "XGBoost":
        "results/lamda_xgboost_monthly_monitoring.csv",

    "LightGBM":
        "results/lamda_lightgbm_monthly_monitoring.csv"
}


SIGNALS = {
    "confidence": "mean_confidence",
    "entropy": "mean_entropy",
    "feature_drift": "mean_ks",
    "prediction_shift": "prediction_shift_pct"
}


all_results = []


for model_name, filename in MODELS.items():

    print("\n" + "=" * 70)
    print(model_name.upper())
    print("=" * 70)

    d = pd.read_csv(filename)

    d["date"] = pd.to_datetime(d["month"])
    d = d.sort_values("date").reset_index(drop=True)

    # --------------------------------------------------------
    # DEVELOPMENT PERIOD
    # --------------------------------------------------------

    development = d[
        d["date"].dt.year.isin([2017, 2018, 2019])
    ].copy()

    development["next_recall"] = development["recall"].shift(-1)
    development["future_drop"] = (
        development["recall"] - development["next_recall"]
    )

    development["future_event"] = (
        development["future_drop"] >= 0.10
    )

    development = development.dropna(
        subset=["next_recall"]
    ).copy()

    # --------------------------------------------------------
    # CALIBRATION THRESHOLDS
    #
    # Same fixed rule used in the previous experiments:
    #
    # confidence -> lower 25th percentile
    # other signals -> upper 75th percentile
    # --------------------------------------------------------

    confidence_threshold = development[
        "mean_confidence"
    ].quantile(0.25)

    entropy_threshold = development[
        "mean_entropy"
    ].quantile(0.75)

    feature_threshold = development[
        "mean_ks"
    ].quantile(0.75)

    shift_threshold = development[
        "prediction_shift_pct"
    ].quantile(0.75)

    print("\nCalibration thresholds:")
    print(f"Confidence < {confidence_threshold:.6f}")
    print(f"Entropy    > {entropy_threshold:.6f}")
    print(f"Feature KS > {feature_threshold:.6f}")
    print(f"Shift      > {shift_threshold:.6f}")

    # --------------------------------------------------------
    # FINAL TEST PERIOD
    # --------------------------------------------------------

    test = d[
        d["date"].dt.year.isin([2023, 2024])
    ].copy()

    test["next_recall"] = test["recall"].shift(-1)
    test["future_drop"] = (
        test["recall"] - test["next_recall"]
    )

    test["future_event"] = (
        test["future_drop"] >= 0.10
    )

    test = test.dropna(
        subset=["next_recall"]
    ).copy()

    # --------------------------------------------------------
    # FOUR ABNORMAL SIGNALS
    # --------------------------------------------------------

    test["confidence_abnormal"] = (
        test["mean_confidence"] < confidence_threshold
    )

    test["entropy_abnormal"] = (
        test["mean_entropy"] > entropy_threshold
    )

    test["feature_drift_abnormal"] = (
        test["mean_ks"] > feature_threshold
    )

    test["prediction_shift_abnormal"] = (
        test["prediction_shift_pct"] > shift_threshold
    )

    # Count abnormal signals
    test["abnormal_signal_count"] = (
        test["confidence_abnormal"].astype(int)
        + test["entropy_abnormal"].astype(int)
        + test["feature_drift_abnormal"].astype(int)
        + test["prediction_shift_abnormal"].astype(int)
    )

    # --------------------------------------------------------
    # 3-OF-4 RAW WARNING
    # --------------------------------------------------------

    test["candidate_3of4"] = (
        test["abnormal_signal_count"] >= 3
    )

    # --------------------------------------------------------
    # PERSISTENCE
    #
    # Warning only when 3-of-4 occurs in:
    # current month AND previous month.
    # --------------------------------------------------------

    test["persistent_3of4"] = (
        test["candidate_3of4"]
        & test["candidate_3of4"].shift(1).fillna(False)
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    y_true = test["future_event"].astype(int)
    y_pred = test["persistent_3of4"].astype(int)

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

    far = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    print("\nFINAL TEST")
    print(f"Observations: {len(test)}")
    print(f"Events:       {int(y_true.sum())}")

    print("\nConfusion matrix:")
    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TN: {tn}")

    print("\nPerformance:")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"FAR:       {far:.4f}")

    print("\nPersistent warnings:")

    warning_rows = test[
        test["persistent_3of4"]
    ][
        ["month", "abnormal_signal_count", "future_event"]
    ]

    if len(warning_rows) == 0:
        print("None")
    else:
        print(
            warning_rows.to_string(index=False)
        )

    # --------------------------------------------------------
    # SAVE DETAILED RESULTS
    # --------------------------------------------------------

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
    )

    test[
        [
            "month",
            "recall",
            "next_recall",
            "future_drop",
            "future_event",
            "confidence_abnormal",
            "entropy_abnormal",
            "feature_drift_abnormal",
            "prediction_shift_abnormal",
            "abnormal_signal_count",
            "candidate_3of4",
            "persistent_3of4"
        ]
    ].to_csv(
        f"results/lamda_{safe_name}_persistent_warning_details.csv",
        index=False
    )

    all_results.append({
        "model": model_name,
        "test_observations": len(test),
        "events": int(y_true.sum()),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarm_rate": far
    })


# ============================================================
# COMBINED SUMMARY
# ============================================================

summary = pd.DataFrame(all_results)

summary.to_csv(
    "results/lamda_persistent_warning_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("LAMDA PERSISTENT 3-OF-4 — ALL MODELS")
print("=" * 70)

print(
    summary.to_string(index=False)
)

print("\nSaved:")
print("results/lamda_persistent_warning_summary.csv")