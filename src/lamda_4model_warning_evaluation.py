from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS = Path("results")

MODEL_FILES = {
    "Random Forest":
        RESULTS / "multi_year_health_signals.csv",

    "Logistic Regression":
        RESULTS / "lamda_logistic_regression_monthly_monitoring.csv",

    "XGBoost":
        RESULTS / "lamda_xgboost_monthly_monitoring.csv",

    "LightGBM":
        RESULTS / "lamda_lightgbm_monthly_monitoring.csv",
}

DETAILS_OUTPUT = (
    RESULTS / "lamda_4model_warning_details.csv"
)

SUMMARY_OUTPUT = (
    RESULTS / "lamda_4model_warning_summary.csv"
)


# ============================================================
# PARAMETERS
# ============================================================

TRAIN_YEARS = [2017, 2018, 2019]

TEST_YEARS = [2023, 2024]

RECALL_DROP_THRESHOLD = 0.10

MIN_ABNORMAL_SIGNALS = 2


# ============================================================
# SIGNAL DEFINITIONS
# ============================================================

SIGNALS = {
    "Confidence": {
        "column": "mean_confidence",
        "direction": "lower"
    },

    "Entropy": {
        "column": "mean_entropy",
        "direction": "higher"
    },

    "Feature Drift": {
        "column": "mean_ks",
        "direction": "higher"
    },

    "Prediction Shift": {
        "column": "prediction_shift_pct",
        "direction": "higher"
    },
}


# ============================================================
# STORAGE
# ============================================================

all_details = []

all_summary = []


# ============================================================
# PROCESS EACH MODEL
# ============================================================

for model_name, input_file in MODEL_FILES.items():

    print("\n" + "=" * 70)
    print(model_name.upper())
    print("=" * 70)

    print(f"Loading: {input_file}")

    if not input_file.exists():

        print(
            f"WARNING: File not found: {input_file}"
        )

        continue

    df = pd.read_csv(input_file)

    # --------------------------------------------------------
    # DATE
    # --------------------------------------------------------

    df["month"] = pd.to_datetime(
        df["month"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["month"]
    ).sort_values(
        "month"
    ).reset_index(
        drop=True
    )

    df["year"] = df["month"].dt.year

    # --------------------------------------------------------
    # NEXT-MONTH RECALL
    # --------------------------------------------------------

    df["next_recall"] = df["recall"].shift(-1)

    # --------------------------------------------------------
    # FUTURE DETERIORATION EVENT
    # --------------------------------------------------------

    df["recall_drop"] = (
        df["recall"] - df["next_recall"]
    )

    df["future_failure"] = (
        df["recall_drop"]
        >= RECALL_DROP_THRESHOLD
    )

    # --------------------------------------------------------
    # TRAIN / TEST
    # --------------------------------------------------------

    train = df[
        df["year"].isin(TRAIN_YEARS)
    ].copy()

    test = df[
        df["year"].isin(TEST_YEARS)
    ].copy()

    # Last row has no next month
    test = test[
        test["next_recall"].notna()
    ].copy()

    print(
        f"Training observations: {len(train)}"
    )

    print(
        f"Testing observations: {len(test)}"
    )

    print(
        f"Future deterioration events in test: "
        f"{int(test['future_failure'].sum())}"
    )

    # ========================================================
    # CALIBRATE THRESHOLDS
    # ========================================================

    thresholds = {}

    print("\nCalibrated thresholds:")

    for signal_name, config in SIGNALS.items():

        column = config["column"]

        if config["direction"] == "lower":

            threshold = train[column].quantile(
                0.25
            )

            thresholds[signal_name] = threshold

            print(
                f"{signal_name}: "
                f"< {threshold:.6f}"
            )

        else:

            threshold = train[column].quantile(
                0.75
            )

            thresholds[signal_name] = threshold

            print(
                f"{signal_name}: "
                f"> {threshold:.6f}"
            )

    # ========================================================
    # GENERATE WARNINGS
    # ========================================================

    for signal_name, config in SIGNALS.items():

        column = config["column"]

        threshold = thresholds[signal_name]

        if config["direction"] == "lower":

            test[
                f"{signal_name}_abnormal"
            ] = (
                test[column] < threshold
            )

        else:

            test[
                f"{signal_name}_abnormal"
            ] = (
                test[column] > threshold
            )

    abnormal_columns = [
        f"{signal}_abnormal"
        for signal in SIGNALS
    ]

    test["abnormal_signal_count"] = (
        test[abnormal_columns]
        .sum(axis=1)
    )

    test["warning"] = (
        test["abnormal_signal_count"]
        >= MIN_ABNORMAL_SIGNALS
    )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    tp = int(
        (
            test["warning"]
            & test["future_failure"]
        ).sum()
    )

    fp = int(
        (
            test["warning"]
            & ~test["future_failure"]
        ).sum()
    )

    tn = int(
        (
            ~test["warning"]
            & ~test["future_failure"]
        ).sum()
    )

    fn = int(
        (
            ~test["warning"]
            & test["future_failure"]
        ).sum()
    )

    # ========================================================
    # METRICS
    # ========================================================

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

    accuracy = (
        (tp + tn) / len(test)
        if len(test) > 0
        else 0
    )

    warnings = int(
        test["warning"].sum()
    )

    events = int(
        test["future_failure"].sum()
    )

    # ========================================================
    # SAVE DETAIL RECORDS
    # ========================================================

    detail_columns = [
        "month",
        "recall",
        "next_recall",
        "recall_drop",
        "future_failure",
        "abnormal_signal_count",
        "warning",
    ]

    for signal_name in SIGNALS:

        detail_columns.append(
            SIGNALS[signal_name]["column"]
        )

        detail_columns.append(
            f"{signal_name}_abnormal"
        )

    model_test = test[
        detail_columns
    ].copy()

    model_test.insert(
        0,
        "model",
        model_name
    )

    all_details.append(
        model_test
    )

    # ========================================================
    # SAVE SUMMARY
    # ========================================================

    summary = {
        "model": model_name,

        "train_observations":
            len(train),

        "test_observations":
            len(test),

        "future_events":
            events,

        "warnings":
            warnings,

        "TP":
            tp,

        "FP":
            fp,

        "TN":
            tn,

        "FN":
            fn,

        "accuracy":
            accuracy,

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,

        "false_alarm_rate":
            false_alarm_rate,

        "confidence_threshold":
            thresholds["Confidence"],

        "entropy_threshold":
            thresholds["Entropy"],

        "feature_drift_threshold":
            thresholds["Feature Drift"],

        "prediction_shift_threshold":
            thresholds["Prediction Shift"],
    }

    all_summary.append(
        summary
    )

    # ========================================================
    # DISPLAY
    # ========================================================

    print("\nWarning results:")

    print(
        f"Events:           {events}"
    )

    print(
        f"Warnings:         {warnings}"
    )

    print(
        f"TP: {tp}   FP: {fp}   "
        f"TN: {tn}   FN: {fn}"
    )

    print(
        f"Accuracy:         {accuracy:.4f}"
    )

    print(
        f"Precision:        {precision:.4f}"
    )

    print(
        f"Recall:           {recall:.4f}"
    )

    print(
        f"F1:               {f1:.4f}"
    )

    print(
        f"False Alarm Rate: {false_alarm_rate:.4f}"
    )


# ============================================================
# COMBINE RESULTS
# ============================================================

if all_details:

    details_df = pd.concat(
        all_details,
        ignore_index=True
    )

    details_df.to_csv(
        DETAILS_OUTPUT,
        index=False
    )


if all_summary:

    summary_df = pd.DataFrame(
        all_summary
    )

    summary_df.to_csv(
        SUMMARY_OUTPUT,
        index=False
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("LAMDA 4-MODEL WARNING EVALUATION SUMMARY")
print("=" * 70)

if all_summary:

    print(
        summary_df[
            [
                "model",
                "test_observations",
                "future_events",
                "warnings",
                "TP",
                "FP",
                "TN",
                "FN",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "false_alarm_rate",
            ]
        ].to_string(
            index=False
        )
    )

    print("\nSaved:")
    print(DETAILS_OUTPUT)
    print(SUMMARY_OUTPUT)

else:

    print(
        "No model results were generated."
    )

print("\nDone.")