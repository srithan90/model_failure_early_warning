"""
BODMAS 4-Model Early-Warning Evaluation

Models:
1. Random Forest
2. Logistic Regression
3. XGBoost
4. LightGBM

Method:
- Use health signals at month t
- Predict whether Recall will drop at month t+1
- Warning = at least 2 of 4 signals are abnormal
- Abnormal = signal above its 75th percentile
- Target = next-month Recall drop >= 1 percentage point

IMPORTANT:
This is an exploratory evaluation because BODMAS contains
only 9 monthly observations.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

FILES = {
    "Random Forest":
        RESULTS / "bodmas_random_forest_monthly_monitoring.csv",

    "Logistic Regression":
        RESULTS / "bodmas_logistic_regression_monthly_monitoring.csv",

    "XGBoost":
        RESULTS / "bodmas_xgboost_monthly_monitoring.csv",

    "LightGBM":
        RESULTS / "bodmas_lightgbm_monthly_monitoring.csv",
}


SIGNALS = [
    "mean_confidence",
    "mean_entropy",
    "mean_ks",
    "prediction_shift_pct",
]


SIGNAL_NAMES = {
    "mean_confidence": "Confidence",
    "mean_entropy": "Entropy",
    "mean_ks": "Feature Drift",
    "prediction_shift_pct": "Prediction Shift",
}


# ============================================================
# LOAD MODEL DATA
# ============================================================

all_results = []


for model_name, file_path in FILES.items():

    print("\n" + "=" * 70)
    print(f"Processing {model_name}")
    print("=" * 70)

    if not file_path.exists():

        print(f"Missing file: {file_path}")
        continue

    df = pd.read_csv(file_path)

    df["date"] = pd.to_datetime(df["month"])

    df = df.sort_values("date").reset_index(drop=True)


    # --------------------------------------------------------
    # Next-month Recall
    # --------------------------------------------------------

    df["next_date"] = df["date"].shift(-1)

    df["next_recall"] = df["recall"].shift(-1)

    df["expected_next_date"] = (
        df["date"] + pd.DateOffset(months=1)
    )


    # Keep only actual consecutive months

    df = df[
        df["next_date"] == df["expected_next_date"]
    ].copy()


    # --------------------------------------------------------
    # Recall deterioration target
    # --------------------------------------------------------

    # 1 percentage point = 0.01

    df["recall_drop"] = (
        df["recall"] - df["next_recall"]
    )


    df["future_degradation"] = (
        df["recall_drop"] >= 0.01
    )


    # --------------------------------------------------------
    # Calculate 75th percentile thresholds
    # --------------------------------------------------------

    thresholds = {}

    for signal in SIGNALS:

        thresholds[signal] = df[signal].quantile(0.75)


    print("\nSignal thresholds:")

    for signal, threshold in thresholds.items():

        print(
            f"{SIGNAL_NAMES[signal]:20s}: "
            f"{threshold:.6f}"
        )


    # --------------------------------------------------------
    # Signal abnormality
    # --------------------------------------------------------

    # Important:
    # For confidence, LOW values are abnormal.
    #
    # For entropy, feature drift and prediction shift,
    # HIGH values are abnormal.

    df["confidence_abnormal"] = (
        df["mean_confidence"]
        <= df["mean_confidence"].quantile(0.25)
    )


    df["entropy_abnormal"] = (
        df["mean_entropy"]
        >= thresholds["mean_entropy"]
    )


    df["feature_drift_abnormal"] = (
        df["mean_ks"]
        >= thresholds["mean_ks"]
    )


    df["prediction_shift_abnormal"] = (
        df["prediction_shift_pct"]
        >= thresholds["prediction_shift_pct"]
    )


    # --------------------------------------------------------
    # Count abnormal signals
    # --------------------------------------------------------

    df["abnormal_signal_count"] = (
        df["confidence_abnormal"].astype(int)
        + df["entropy_abnormal"].astype(int)
        + df["feature_drift_abnormal"].astype(int)
        + df["prediction_shift_abnormal"].astype(int)
    )


    # Warning if at least 2 of 4 signals are abnormal

    df["warning"] = (
        df["abnormal_signal_count"] >= 2
    )


    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    tp = (
        (df["warning"] == True)
        & (df["future_degradation"] == True)
    ).sum()


    fp = (
        (df["warning"] == True)
        & (df["future_degradation"] == False)
    ).sum()


    tn = (
        (df["warning"] == False)
        & (df["future_degradation"] == False)
    ).sum()


    fn = (
        (df["warning"] == False)
        & (df["future_degradation"] == True)
    ).sum()


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0
    )


    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0
    )


    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0
    )


    false_alarm_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )


    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    print("\nWarning evaluation:")

    print(
        f"Observations:       {len(df)}"
    )

    print(
        f"Future degradation: {df['future_degradation'].sum()}"
    )

    print(
        f"Warnings:            {df['warning'].sum()}"
    )


    print("\nConfusion Matrix:")

    print(
        f"TP = {tp}"
    )

    print(
        f"FP = {fp}"
    )

    print(
        f"TN = {tn}"
    )

    print(
        f"FN = {fn}"
    )


    print("\nMetrics:")

    print(
        f"Precision:       {precision:.4f}"
    )

    print(
        f"Recall:          {recall:.4f}"
    )

    print(
        f"F1-score:        {f1:.4f}"
    )

    print(
        f"False Alarm Rate: {false_alarm_rate:.4f}"
    )


    # --------------------------------------------------------
    # Save row-level results
    # --------------------------------------------------------

    output = df[
        [
            "date",
            "recall",
            "next_recall",
            "recall_drop",
            "mean_confidence",
            "mean_entropy",
            "mean_ks",
            "prediction_shift_pct",
            "confidence_abnormal",
            "entropy_abnormal",
            "feature_drift_abnormal",
            "prediction_shift_abnormal",
            "abnormal_signal_count",
            "warning",
            "future_degradation",
        ]
    ].copy()


    output["model"] = model_name


    all_results.append(output)


# ============================================================
# COMBINE RESULTS
# ============================================================

if len(all_results) == 0:

    raise RuntimeError(
        "No model result files were found."
    )


combined = pd.concat(
    all_results,
    ignore_index=True
)


combined.to_csv(
    RESULTS / "bodmas_4model_warning_details.csv",
    index=False
)


# ============================================================
# SUMMARY TABLE
# ============================================================

summary = []


for model_name in FILES.keys():

    part = combined[
        combined["model"] == model_name
    ]


    if len(part) == 0:
        continue


    tp = (
        (part["warning"] == True)
        & (part["future_degradation"] == True)
    ).sum()


    fp = (
        (part["warning"] == True)
        & (part["future_degradation"] == False)
    ).sum()


    tn = (
        (part["warning"] == False)
        & (part["future_degradation"] == False)
    ).sum()


    fn = (
        (part["warning"] == False)
        & (part["future_degradation"] == True)
    ).sum()


    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0
    )


    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0
    )


    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0
    )


    far = (
        fp / (fp + tn)
        if fp + tn > 0
        else 0
    )


    summary.append(
        {
            "model": model_name,
            "observations": len(part),
            "future_degradation_events":
                int(part["future_degradation"].sum()),
            "warnings":
                int(part["warning"].sum()),
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_alarm_rate": far,
        }
    )


summary_df = pd.DataFrame(summary)


summary_df.to_csv(
    RESULTS / "bodmas_4model_warning_summary.csv",
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)

print(
    "BODMAS 4-MODEL EARLY-WARNING EVALUATION"
)

print("=" * 70)


print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


print("\nSaved:")

print(
    "results\\bodmas_4model_warning_details.csv"
)

print(
    "results\\bodmas_4model_warning_summary.csv"
)

print("\nDone.")