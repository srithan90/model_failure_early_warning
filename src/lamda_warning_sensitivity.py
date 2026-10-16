from pathlib import Path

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

OUTPUT_FILE = (
    RESULTS / "lamda_warning_sensitivity_analysis.csv"
)


# ============================================================
# SETTINGS
# ============================================================

TRAIN_YEARS = [2017, 2018, 2019]
TEST_YEARS = [2023, 2024]

RECALL_DROP_THRESHOLD = 0.10

# Percentage of training observations considered abnormal
ANOMALY_PERCENTILES = [70, 75, 80, 85]

# Number of abnormal signals required for warning
WARNING_COUNTS = [1, 2, 3, 4]


# ============================================================
# SIGNALS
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

all_results = []


# ============================================================
# PROCESS MODELS
# ============================================================

for model_name, input_file in MODEL_FILES.items():

    print("\n" + "=" * 70)
    print(model_name.upper())
    print("=" * 70)

    df = pd.read_csv(input_file)

    df["month"] = pd.to_datetime(
        df["month"],
        errors="coerce"
    )

    df = (
        df.dropna(subset=["month"])
        .sort_values("month")
        .reset_index(drop=True)
    )

    df["year"] = df["month"].dt.year

    # --------------------------------------------------------
    # NEXT-MONTH RECALL
    # --------------------------------------------------------

    df["next_recall"] = df["recall"].shift(-1)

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
        f"Future deterioration events: "
        f"{int(test['future_failure'].sum())}"
    )

    # ========================================================
    # TEST DIFFERENT PERCENTILES
    # ========================================================

    for percentile in ANOMALY_PERCENTILES:

        # ----------------------------------------------------
        # CALCULATE THRESHOLDS
        # ----------------------------------------------------

        thresholds = {}

        for signal_name, config in SIGNALS.items():

            column = config["column"]

            if config["direction"] == "higher":

                threshold = train[column].quantile(
                    percentile / 100
                )

            else:

                # For confidence, lower values are abnormal.
                # Therefore use the lower-tail percentile.
                threshold = train[column].quantile(
                    1 - percentile / 100
                )

            thresholds[signal_name] = threshold

        # ----------------------------------------------------
        # CALCULATE ABNORMAL SIGNALS
        # ----------------------------------------------------

        abnormal_columns = []

        for signal_name, config in SIGNALS.items():

            column = config["column"]
            threshold = thresholds[signal_name]

            abnormal_column = (
                f"{signal_name}_abnormal"
            )

            abnormal_columns.append(
                abnormal_column
            )

            if config["direction"] == "higher":

                test[abnormal_column] = (
                    test[column] > threshold
                )

            else:

                test[abnormal_column] = (
                    test[column] < threshold
                )

        test["abnormal_signal_count"] = (
            test[abnormal_columns].sum(axis=1)
        )

        # ====================================================
        # TEST DIFFERENT WARNING RULES
        # ====================================================

        for required_signals in WARNING_COUNTS:

            test["warning"] = (
                test["abnormal_signal_count"]
                >= required_signals
            )

            # ------------------------------------------------
            # CONFUSION MATRIX
            # ------------------------------------------------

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

            # ------------------------------------------------
            # METRICS
            # ------------------------------------------------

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

            false_alarm_rate = (
                fp / (fp + tn)
                if fp + tn > 0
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

            # ------------------------------------------------
            # STORE
            # ------------------------------------------------

            all_results.append({
                "model": model_name,

                "anomaly_percentile":
                    percentile,

                "required_abnormal_signals":
                    required_signals,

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
            })


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY
# ============================================================

print("\n" + "=" * 70)
print("WARNING SENSITIVITY ANALYSIS")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)

print("\nSaved to:")
print(OUTPUT_FILE)

print("\nDone.")