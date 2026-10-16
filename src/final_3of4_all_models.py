import os
import pandas as pd


# ============================================================
# FINAL FROZEN 3-OF-4 WARNING SYSTEM
# ============================================================
#
# SAME WARNING RULE FOR ALL EXPERIMENTS:
#
#   >= 3 of 4 health signals abnormal -> WARNING
#
# Signals:
#   1. Confidence
#   2. Entropy
#   3. Feature Drift
#   4. Prediction Shift
#
# Dataset-specific reference/development periods:
#
# LAMDA:
#   Development: 2017-2018
#   Test:        2023-2024
#
# BODMAS:
#   Development/reference: 2019
#   Test/deployment:       2020
#
# EMBER:
#   Development/reference: Jan-Jun 2018
#   Test/deployment:       Jul-Dec 2018
#
# IMPORTANT:
#   No threshold optimization is performed here.
#   The 3-of-4 warning mechanism is frozen.
# ============================================================


OUTPUT_FILE = (
    "results/final_3of4_all_models_warning_summary.csv"
)


EXPERIMENTS = [

    # ========================================================
    # LAMDA
    # ========================================================

    {
        "dataset": "LAMDA",
        "model": "Random Forest",
        "file": "results/multi_year_health_signals.csv",
        "dev_type": "years",
        "dev_years": [2017, 2018],
        "test_type": "years",
        "test_years": [2023, 2024],
    },

    {
        "dataset": "LAMDA",
        "model": "Logistic Regression",
        "file":
            "results/lamda_logistic_regression_monthly_monitoring.csv",
        "dev_type": "years",
        "dev_years": [2017, 2018],
        "test_type": "years",
        "test_years": [2023, 2024],
    },

    {
        "dataset": "LAMDA",
        "model": "XGBoost",
        "file":
            "results/lamda_xgboost_monthly_monitoring.csv",
        "dev_type": "years",
        "dev_years": [2017, 2018],
        "test_type": "years",
        "test_years": [2023, 2024],
    },

    {
        "dataset": "LAMDA",
        "model": "LightGBM",
        "file":
            "results/lamda_lightgbm_monthly_monitoring.csv",
        "dev_type": "years",
        "dev_years": [2017, 2018],
        "test_type": "years",
        "test_years": [2023, 2024],
    },


    # ========================================================
    # BODMAS
    # ========================================================

    {
        "dataset": "BODMAS",
        "model": "Random Forest",
        "file":
            "results/bodmas_random_forest_monthly_monitoring.csv",
        "dev_type": "years",
        "dev_years": [2019],
        "test_type": "years",
        "test_years": [2020],
    },

    {
        "dataset": "BODMAS",
        "model": "Logistic Regression",
        "file":
            "results/bodmas_logistic_regression_monthly_monitoring.csv",
        "dev_type": "years",
        "dev_years": [2019],
        "test_type": "years",
        "test_years": [2020],
    },

    {
        "dataset": "BODMAS",
        "model": "XGBoost",
        "file":
            "results/bodmas_xgboost_monthly_monitoring.csv",
        "dev_type": "years",
        "dev_years": [2019],
        "test_type": "years",
        "test_years": [2020],
    },

    {
        "dataset": "BODMAS",
        "model": "LightGBM",
        "file":
            "results/bodmas_lightgbm_monthly_monitoring.csv",
        "dev_type": "years",
        "dev_years": [2019],
        "test_type": "years",
        "test_years": [2020],
    },


    # ========================================================
    # EMBER
    # ========================================================

    {
        "dataset": "EMBER",
        "model": "Random Forest",
        "file":
            "results/ember_random_forest_monthly_monitoring.csv",
        "dev_type": "months",
        "dev_months": [1, 2, 3, 4, 5, 6],
        "test_type": "months",
        "test_months": [7, 8, 9, 10, 11, 12],
    },

    {
        "dataset": "EMBER",
        "model": "Logistic Regression",
        "file":
            "results/ember_logistic_regression_monthly_monitoring.csv",
        "dev_type": "months",
        "dev_months": [1, 2, 3, 4, 5, 6],
        "test_type": "months",
        "test_months": [7, 8, 9, 10, 11, 12],
    },

    {
        "dataset": "EMBER",
        "model": "XGBoost",
        "file":
            "results/ember_xgboost_monthly_monitoring.csv",
        "dev_type": "months",
        "dev_months": [1, 2, 3, 4, 5, 6],
        "test_type": "months",
        "test_months": [7, 8, 9, 10, 11, 12],
    },

    {
        "dataset": "EMBER",
        "model": "LightGBM",
        "file":
            "results/ember_lightgbm_monthly_monitoring.csv",
        "dev_type": "months",
        "dev_months": [1, 2, 3, 4, 5, 6],
        "test_type": "months",
        "test_months": [7, 8, 9, 10, 11, 12],
    },
]


# ============================================================
# STANDARDIZE COLUMNS
# ============================================================

def standardize_columns(df):

    rename_map = {}

    for col in df.columns:

        c = col.lower().strip()

        if c in ["month", "date", "period"]:
            rename_map[col] = "month"

        elif c in [
            "mean_confidence",
            "confidence"
        ]:
            rename_map[col] = "mean_confidence"

        elif c in [
            "mean_entropy",
            "entropy"
        ]:
            rename_map[col] = "mean_entropy"

        elif c in [
            "mean_ks",
            "feature_drift",
            "ks"
        ]:
            rename_map[col] = "mean_ks"

        elif c in [
            "prediction_shift_pct",
            "prediction_shift",
            "prediction_shift_percent"
        ]:
            rename_map[col] = "prediction_shift_pct"

        elif c == "recall":
            rename_map[col] = "recall"

    return df.rename(columns=rename_map)


# ============================================================
# FUTURE RECALL / EVENT
# ============================================================

def add_future_recall(df):

    df = df.copy()

    lookup = (
        df
        .set_index("month")["recall"]
    )

    next_month = (
        df["month"] +
        pd.offsets.MonthBegin(1)
    )

    df["next_recall"] = (
        next_month.map(lookup)
    )

    df["has_next_month"] = (
        df["next_recall"].notna()
    )

    # >= 10 percentage-point Recall drop
    df["future_event"] = (
        df["has_next_month"]
        &
        (
            (df["recall"] - df["next_recall"])
            >= 0.10
        )
    )

    return df


# ============================================================
# SELECT DEVELOPMENT DATA
# ============================================================

def get_development_data(df, exp):

    if exp["dev_type"] == "years":

        return df[
            df["month"].dt.year.isin(
                exp["dev_years"]
            )
        ].copy()

    if exp["dev_type"] == "months":

        return df[
            df["month"].dt.month.isin(
                exp["dev_months"]
            )
        ].copy()

    raise ValueError(
        "Unknown development type"
    )


# ============================================================
# SELECT TEST DATA
# ============================================================

def get_test_data(df, exp):

    if exp["test_type"] == "years":

        return df[
            df["month"].dt.year.isin(
                exp["test_years"]
            )
        ].copy()

    if exp["test_type"] == "months":

        return df[
            df["month"].dt.month.isin(
                exp["test_months"]
            )
        ].copy()

    raise ValueError(
        "Unknown test type"
    )


# ============================================================
# THRESHOLDS
# ============================================================

def calculate_thresholds(development):

    if len(development) == 0:

        raise ValueError(
            "Development data is empty."
        )

    return {

        # Low confidence = abnormal
        "confidence":
            development[
                "mean_confidence"
            ].quantile(0.25),

        # High entropy = abnormal
        "entropy":
            development[
                "mean_entropy"
            ].quantile(0.75),

        # High feature drift = abnormal
        "feature_drift":
            development[
                "mean_ks"
            ].quantile(0.75),

        # High prediction shift = abnormal
        "prediction_shift":
            development[
                "prediction_shift_pct"
            ].quantile(0.75),
    }


# ============================================================
# SIGNALS
# ============================================================

def add_signals(df, thresholds):

    df = df.copy()

    df["confidence_abnormal"] = (
        df["mean_confidence"]
        <= thresholds["confidence"]
    )

    df["entropy_abnormal"] = (
        df["mean_entropy"]
        >= thresholds["entropy"]
    )

    df["feature_drift_abnormal"] = (
        df["mean_ks"]
        >= thresholds["feature_drift"]
    )

    df["prediction_shift_abnormal"] = (
        df["prediction_shift_pct"]
        >= thresholds["prediction_shift"]
    )

    signal_columns = [
        "confidence_abnormal",
        "entropy_abnormal",
        "feature_drift_abnormal",
        "prediction_shift_abnormal",
    ]

    df["abnormal_signal_count"] = (
        df[signal_columns].sum(axis=1)
    )

    # ========================================================
    # FROZEN FINAL RULE
    # ========================================================

    df["warning"] = (
        df["abnormal_signal_count"] >= 3
    )

    return df


# ============================================================
# EVALUATION
# ============================================================

def evaluate(test):

    d = test[
        test["has_next_month"]
    ].copy()

    y_true = (
        d["future_event"]
        .astype(bool)
    )

    y_pred = (
        d["warning"]
        .astype(bool)
    )

    tp = int(
        (y_true & y_pred).sum()
    )

    fp = int(
        (~y_true & y_pred).sum()
    )

    tn = int(
        (~y_true & ~y_pred).sum()
    )

    fn = int(
        (y_true & ~y_pred).sum()
    )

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
        2 * precision * recall /
        (precision + recall)
        if precision + recall > 0
        else 0
    )

    far = (
        fp / (fp + tn)
        if fp + tn > 0
        else 0
    )

    accuracy = (
        (tp + tn) / len(d)
        if len(d) > 0
        else 0
    )

    return {
        "observations": len(d),
        "future_events": int(y_true.sum()),
        "warnings": int(y_pred.sum()),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "false_alarm_rate": far,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("FINAL FROZEN 3-OF-4 WARNING SYSTEM")
    print("3 DATASETS × 4 MODELS")
    print("=" * 80)

    results = []

    for exp in EXPERIMENTS:

        dataset = exp["dataset"]
        model = exp["model"]
        file = exp["file"]

        print("\n" + "-" * 80)
        print(
            f"{dataset} — {model}"
        )
        print("-" * 80)

        if not os.path.exists(file):

            print(
                f"ERROR: File not found: {file}"
            )

            continue

        df = pd.read_csv(file)

        df = standardize_columns(df)

        required = [
            "month",
            "mean_confidence",
            "mean_entropy",
            "mean_ks",
            "prediction_shift_pct",
            "recall",
        ]

        missing = [
            c for c in required
            if c not in df.columns
        ]

        if missing:

            print(
                "ERROR: Missing columns:",
                missing
            )

            continue

        df["month"] = pd.to_datetime(
            df["month"],
            errors="coerce"
        )

        df = df.dropna(
            subset=["month"]
        )

        df = df.sort_values(
            "month"
        ).reset_index(drop=True)

        # ----------------------------------------------------
        # Future Recall/event
        # ----------------------------------------------------

        df = add_future_recall(df)

        # ----------------------------------------------------
        # Development/reference period
        # ----------------------------------------------------

        development = get_development_data(
            df,
            exp
        )

        print(
            f"Development observations: "
            f"{len(development)}"
        )

        if len(development) == 0:

            print(
                "ERROR: No development observations."
            )

            print(
                "Available date range:",
                df["month"].min(),
                "to",
                df["month"].max()
            )

            continue

        # ----------------------------------------------------
        # Thresholds
        # ----------------------------------------------------

        thresholds = calculate_thresholds(
            development
        )

        print(
            f"Confidence threshold: "
            f"{thresholds['confidence']:.6f}"
        )

        print(
            f"Entropy threshold: "
            f"{thresholds['entropy']:.6f}"
        )

        print(
            f"Feature drift threshold: "
            f"{thresholds['feature_drift']:.6f}"
        )

        print(
            f"Prediction shift threshold: "
            f"{thresholds['prediction_shift']:.6f}"
        )

        # ----------------------------------------------------
        # Apply frozen warning rule
        # ----------------------------------------------------

        df = add_signals(
            df,
            thresholds
        )

        # ----------------------------------------------------
        # Test period
        # ----------------------------------------------------

        test = get_test_data(
            df,
            exp
        )

        print(
            f"Test observations: "
            f"{len(test)}"
        )

        # ----------------------------------------------------
        # Evaluate
        # ----------------------------------------------------

        result = evaluate(test)

        result["Dataset"] = dataset
        result["Model"] = model

        results.append(
            {
                "Dataset": dataset,
                "Model": model,
                **result,
            }
        )

        print(
            f"Future events: "
            f"{result['future_events']}"
        )

        print(
            f"Warnings: "
            f"{result['warnings']}"
        )

        print(
            f"TP={result['TP']} "
            f"FP={result['FP']} "
            f"TN={result['TN']} "
            f"FN={result['FN']}"
        )

        print(
            f"Precision: "
            f"{result['precision']:.4f}"
        )

        print(
            f"Recall: "
            f"{result['recall']:.4f}"
        )

        print(
            f"F1: "
            f"{result['F1']:.4f}"
        )

        print(
            f"False Alarm Rate: "
            f"{result['false_alarm_rate']:.4f}"
        )

    # ========================================================
    # FINAL TABLE
    # ========================================================

    results_df = pd.DataFrame(results)

    if len(results_df) == 0:

        raise RuntimeError(
            "No experiments were successfully evaluated."
        )

    results_df = results_df[
        [
            "Dataset",
            "Model",
            "observations",
            "future_events",
            "warnings",
            "TP",
            "FP",
            "TN",
            "FN",
            "accuracy",
            "precision",
            "recall",
            "F1",
            "false_alarm_rate",
        ]
    ]

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 80)
    print("FINAL WARNING-SYSTEM RESULTS")
    print("=" * 80)

    print(
        results_df.to_string(
            index=False
        )
    )

    print("\nSaved:")
    print(OUTPUT_FILE)

    print("\nCompleted.")


if __name__ == "__main__":
    main()