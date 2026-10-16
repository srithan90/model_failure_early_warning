import os
import numpy as np
import pandas as pd


# ============================================================
# FINAL IMPROVED WARNING-SYSTEM EXPERIMENT
# ============================================================
#
# Development : 2017-2018
# Validation   : 2019
# Final Test   : 2023-2024
#
# Baseline:
#   2 or more of 4 signals abnormal
#
# Candidate 1:
#   3 or more of 4 signals abnormal
#
# Candidate 2:
#   2 or more abnormal signals for 2 consecutive months
#
# Candidate 3:
#   3 or more abnormal signals
#   OR
#   2 or more abnormal signals for 2 consecutive months
#
# Thresholds are learned from DEVELOPMENT data only.
# Candidate selection is performed using VALIDATION data only.
# FINAL TEST is used only after the mechanism is frozen.
# ============================================================


INPUT_FILE = "results/multi_year_health_signals.csv"

OUTPUT_DETAILS = "results/final_warning_improved_details.csv"
OUTPUT_SUMMARY = "results/final_warning_improved_summary.csv"
OUTPUT_SELECTION = "results/final_warning_selection.csv"


SIGNALS = [
    "confidence_abnormal",
    "entropy_abnormal",
    "feature_drift_abnormal",
    "prediction_shift_abnormal",
]


# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------

def load_data():
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    df["month"] = pd.to_datetime(df["month"])

    df = df.sort_values("month").reset_index(drop=True)

    return df


def add_future_recall_and_event(df):
    """
    Create gap-aware next-month Recall.

    An observation is used only when the next calendar month
    actually exists in the data.
    """

    df = df.copy()

    next_month = df["month"] + pd.offsets.MonthBegin(1)

    lookup = df.set_index("month")["recall"]

    df["next_recall"] = next_month.map(lookup)

    # Event = next-month Recall drops by at least 10 percentage points
    df["future_event"] = (
        (df["next_recall"].notna()) &
        ((df["recall"] - df["next_recall"]) >= 0.10)
    )

    # Only rows with a genuine next-month observation
    df["has_next_month"] = df["next_recall"].notna()

    return df


def get_development_thresholds(df):
    """
    Thresholds are calculated ONLY from development data.

    Confidence:
        lower 25th percentile = abnormal

    Other signals:
        upper 75th percentile = abnormal
    """

    dev = df[
        (df["month"].dt.year >= 2017) &
        (df["month"].dt.year <= 2018)
    ].copy()

    if len(dev) == 0:
        raise ValueError("No development observations found.")

    thresholds = {
        "confidence": dev["mean_confidence"].quantile(0.25),
        "entropy": dev["mean_entropy"].quantile(0.75),
        "feature_drift": dev["mean_ks"].quantile(0.75),
        "prediction_shift": dev["prediction_shift_pct"].quantile(0.75),
    }

    return thresholds


def add_abnormal_signals(df, thresholds):
    df = df.copy()

    # Lower confidence is abnormal
    df["confidence_abnormal"] = (
        df["mean_confidence"] <= thresholds["confidence"]
    )

    # Higher entropy is abnormal
    df["entropy_abnormal"] = (
        df["mean_entropy"] >= thresholds["entropy"]
    )

    # Higher feature drift is abnormal
    df["feature_drift_abnormal"] = (
        df["mean_ks"] >= thresholds["feature_drift"]
    )

    # Higher prediction shift is abnormal
    df["prediction_shift_abnormal"] = (
        df["prediction_shift_pct"] >= thresholds["prediction_shift"]
    )

    df["abnormal_signal_count"] = df[SIGNALS].sum(axis=1)

    return df


def add_warning_candidates(df):
    df = df.copy()

    # --------------------------------------------------------
    # Baseline: 2 out of 4
    # --------------------------------------------------------
    df["baseline_warning"] = (
        df["abnormal_signal_count"] >= 2
    )

    # --------------------------------------------------------
    # Candidate 1: 3 out of 4
    # --------------------------------------------------------
    df["candidate_3of4"] = (
        df["abnormal_signal_count"] >= 3
    )

    # --------------------------------------------------------
    # Consecutive abnormality
    #
    # Current month has >=2 abnormal signals
    # AND previous calendar month also has >=2.
    # --------------------------------------------------------

    previous_month = df["month"] - pd.offsets.MonthBegin(1)

    count_lookup = df.set_index("month")["abnormal_signal_count"]

    df["previous_abnormal_count"] = previous_month.map(count_lookup)

    df["persistent_2of4"] = (
        (df["abnormal_signal_count"] >= 2) &
        (df["previous_abnormal_count"] >= 2)
    )

    # --------------------------------------------------------
    # Candidate 3:
    #
    # Strong warning OR persistent warning
    # --------------------------------------------------------

    df["candidate_combined"] = (
        df["candidate_3of4"] |
        df["persistent_2of4"]
    )

    return df


def evaluate_warning(df, warning_column):
    """
    Evaluate warning against next-month deterioration.
    """

    d = df[df["has_next_month"]].copy()

    y_true = d["future_event"].astype(bool)
    y_pred = d[warning_column].astype(bool)

    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    fn = int((y_true & ~y_pred).sum())

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    false_alarm_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0.0
    )

    accuracy = (
        (tp + tn) / len(d)
        if len(d) > 0
        else 0.0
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
        "false_alarm_rate": false_alarm_rate,
    }


def choose_best_candidate(validation_results):
    """
    Selection rule:

    1. Prefer candidates with validation recall >= 0.50.
    2. Among them, maximize precision.
    3. Then maximize F1.
    4. Then minimize false-alarm rate.
    5. Then minimize number of warnings.

    If no candidate reaches recall >= 0.50:
    maximize F1, then precision, then minimize FAR.
    """

    candidates = validation_results.copy()

    acceptable = candidates[
        candidates["recall"] >= 0.50
    ].copy()

    if len(acceptable) > 0:
        acceptable = acceptable.sort_values(
            by=[
                "precision",
                "F1",
                "false_alarm_rate",
                "warnings",
            ],
            ascending=[
                False,
                False,
                True,
                True,
            ],
        )

        return acceptable.iloc[0]["method"]

    candidates = candidates.sort_values(
        by=[
            "F1",
            "precision",
            "false_alarm_rate",
            "warnings",
        ],
        ascending=[
            False,
            False,
            True,
            True,
        ],
    )

    return candidates.iloc[0]["method"]


def main():

    print("=" * 70)
    print("FINAL IMPROVED WARNING-SYSTEM EXPERIMENT")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Load
    # --------------------------------------------------------

    df = load_data()

    print(f"\nLoaded observations: {len(df)}")

    # --------------------------------------------------------
    # 2. Create gap-aware future Recall/event
    # --------------------------------------------------------

    df = add_future_recall_and_event(df)

    # --------------------------------------------------------
    # 3. Development / validation / test
    # --------------------------------------------------------

    df["period"] = "other"

    df.loc[
        df["month"].dt.year.isin([2017, 2018]),
        "period"
    ] = "development"

    df.loc[
        df["month"].dt.year == 2019,
        "period"
    ] = "validation"

    df.loc[
        df["month"].dt.year.isin([2023, 2024]),
        "period"
    ] = "test"

    print("\nPeriod counts:")

    print(
        df[df["period"] != "other"]
        .groupby("period")
        .size()
    )

    # --------------------------------------------------------
    # 4. Learn thresholds ONLY from development
    # --------------------------------------------------------

    thresholds = get_development_thresholds(df)

    print("\nDevelopment thresholds:")
    print(
        f"Confidence       : {thresholds['confidence']:.6f}"
    )
    print(
        f"Entropy          : {thresholds['entropy']:.6f}"
    )
    print(
        f"Feature Drift    : {thresholds['feature_drift']:.6f}"
    )
    print(
        f"Prediction Shift : {thresholds['prediction_shift']:.6f}"
    )

    # --------------------------------------------------------
    # 5. Generate abnormal signals
    # --------------------------------------------------------

    df = add_abnormal_signals(df, thresholds)

    # --------------------------------------------------------
    # 6. Generate candidate warnings
    # --------------------------------------------------------

    df = add_warning_candidates(df)

    # --------------------------------------------------------
    # 7. Candidate methods
    # --------------------------------------------------------

    methods = {
        "baseline_2of4": "baseline_warning",
        "candidate_3of4": "candidate_3of4",
        "persistent_2of4": "persistent_2of4",
        "combined_3of4_or_persistent_2of4": "candidate_combined",
    }

    # --------------------------------------------------------
    # 8. Evaluate candidates on VALIDATION ONLY
    # --------------------------------------------------------

    validation_df = df[
        df["period"] == "validation"
    ].copy()

    validation_results = []

    print("\n" + "=" * 70)
    print("VALIDATION RESULTS")
    print("=" * 70)

    for method_name, column in methods.items():

        result = evaluate_warning(
            validation_df,
            column
        )

        result["method"] = method_name

        validation_results.append(result)

        print(f"\n{method_name}")
        print(
            f"Warnings: {result['warnings']}"
        )
        print(
            f"TP={result['TP']} "
            f"FP={result['FP']} "
            f"TN={result['TN']} "
            f"FN={result['FN']}"
        )
        print(
            f"Precision={result['precision']:.4f}"
        )
        print(
            f"Recall={result['recall']:.4f}"
        )
        print(
            f"F1={result['F1']:.4f}"
        )
        print(
            f"False Alarm Rate={result['false_alarm_rate']:.4f}"
        )

    validation_results_df = pd.DataFrame(
        validation_results
    )

    # --------------------------------------------------------
    # 9. Select ONE mechanism using validation
    # --------------------------------------------------------

    selected_method = choose_best_candidate(
        validation_results_df
    )

    print("\n" + "=" * 70)
    print("SELECTED WARNING MECHANISM")
    print("=" * 70)

    print(selected_method)

    # --------------------------------------------------------
    # 10. FINAL TEST
    # --------------------------------------------------------

    test_df = df[
        df["period"] == "test"
    ].copy()

    selected_column = methods[selected_method]

    final_result = evaluate_warning(
        test_df,
        selected_column
    )

    baseline_result = evaluate_warning(
        test_df,
        methods["baseline_2of4"]
    )

    print("\n" + "=" * 70)
    print("FINAL TEST: BASELINE VS IMPROVED")
    print("=" * 70)

    print("\nBASELINE — 2/4")

    for key, value in baseline_result.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nIMPROVED — " + selected_method)

    for key, value in final_result.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    # --------------------------------------------------------
    # 11. Save detailed observations
    # --------------------------------------------------------

    df["selected_warning"] = df[
        selected_column
    ]

    df["selected_method"] = selected_method

    df.to_csv(
        OUTPUT_DETAILS,
        index=False
    )

    # --------------------------------------------------------
    # 12. Save validation candidate comparison
    # --------------------------------------------------------

    validation_results_df.to_csv(
        OUTPUT_SELECTION,
        index=False
    )

    # --------------------------------------------------------
    # 13. Save final summary
    # --------------------------------------------------------

    summary_rows = []

    baseline_row = {
        "stage": "final_test",
        "method": "baseline_2of4",
        **baseline_result,
    }

    improved_row = {
        "stage": "final_test",
        "method": selected_method,
        **final_result,
    }

    summary_rows.append(baseline_row)
    summary_rows.append(improved_row)

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        OUTPUT_SUMMARY,
        index=False
    )

    # --------------------------------------------------------
    # 14. Print comparison
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)

    comparison = pd.DataFrame(
        [
            {
                "Method": "Baseline 2/4",
                "Warnings": baseline_result["warnings"],
                "TP": baseline_result["TP"],
                "FP": baseline_result["FP"],
                "TN": baseline_result["TN"],
                "FN": baseline_result["FN"],
                "Precision": baseline_result["precision"],
                "Recall": baseline_result["recall"],
                "F1": baseline_result["F1"],
                "FAR": baseline_result["false_alarm_rate"],
            },
            {
                "Method": selected_method,
                "Warnings": final_result["warnings"],
                "TP": final_result["TP"],
                "FP": final_result["FP"],
                "TN": final_result["TN"],
                "FN": final_result["FN"],
                "Precision": final_result["precision"],
                "Recall": final_result["recall"],
                "F1": final_result["F1"],
                "FAR": final_result["false_alarm_rate"],
            },
        ]
    )

    print(comparison.to_string(index=False))

    print("\n" + "=" * 70)
    print("FILES CREATED")
    print("=" * 70)

    print(OUTPUT_DETAILS)
    print(OUTPUT_SELECTION)
    print(OUTPUT_SUMMARY)

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()