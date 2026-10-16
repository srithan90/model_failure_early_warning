import os
import pandas as pd
import numpy as np

RESULTS_DIR = "results"

# Signals used by the warning framework
SIGNALS = {
    "Confidence": "mean_confidence",
    "Entropy": "mean_entropy",
    "Feature Drift": "mean_ks",
    "Prediction Shift": "prediction_shift_pct"
}

# Required signals for each ablation
EXPERIMENTS = {
    "All 4 Signals": [
        "Confidence",
        "Entropy",
        "Feature Drift",
        "Prediction Shift"
    ],
    "Without Confidence": [
        "Entropy",
        "Feature Drift",
        "Prediction Shift"
    ],
    "Without Entropy": [
        "Confidence",
        "Feature Drift",
        "Prediction Shift"
    ],
    "Without Feature Drift": [
        "Confidence",
        "Entropy",
        "Prediction Shift"
    ],
    "Without Prediction Shift": [
        "Confidence",
        "Entropy",
        "Feature Drift"
    ]
}

MODELS = {
    "LAMDA": {
        "Random Forest": "multi_year_health_signals.csv",
        "Logistic Regression": "lamda_logistic_regression_monthly_monitoring.csv",
        "XGBoost": "lamda_xgboost_monthly_monitoring.csv",
        "LightGBM": "lamda_lightgbm_monthly_monitoring.csv"
    },
    "BODMAS": {
        "Random Forest": "bodmas_random_forest_monthly_monitoring.csv",
        "Logistic Regression": "bodmas_logistic_regression_monthly_monitoring.csv",
        "XGBoost": "bodmas_xgboost_monthly_monitoring.csv",
        "LightGBM": "bodmas_lightgbm_monthly_monitoring.csv"
    },
    "EMBER": {
        "Random Forest": "ember_random_forest_monthly_monitoring.csv",
        "Logistic Regression": "ember_logistic_regression_monthly_monitoring.csv",
        "XGBoost": "ember_xgboost_monthly_monitoring.csv",
        "LightGBM": "ember_lightgbm_monthly_monitoring.csv"
    }
}

rows = []

for dataset, model_files in MODELS.items():

    for model, filename in model_files.items():

        path = os.path.join(RESULTS_DIR, filename)

        if not os.path.exists(path):
            print(f"WARNING: Missing {path}")
            continue

        df = pd.read_csv(path)

        df = df.sort_values("month").reset_index(drop=True)

        # Future Recall
        df["next_recall"] = df["recall"].shift(-1)

        # ---------------------------------------------------------
        # Chronological calibration/test split
        # ---------------------------------------------------------

        if dataset == "LAMDA":
            calibration = df[
                df["month"].astype(str).str[:4].isin(
                    ["2017", "2018", "2019"]
                )
            ].copy()

            test = df[
                df["month"].astype(str).str[:4].isin(
                    ["2023", "2024"]
                )
            ].copy()

        elif dataset == "BODMAS":
            calibration = df[
                df["month"].astype(str).str[:4] == "2019"
            ].copy()

            test = df[
                df["month"].astype(str).str[:4] == "2020"
            ].copy()

        else:
            # EMBER:
            # January-June = reference/calibration period
            # July-December = deployment/test period
            calibration = df[
                df["month"].astype(str).str[:7].isin(
                    [
                        "2018-01",
                        "2018-02",
                        "2018-03",
                        "2018-04",
                        "2018-05",
                        "2018-06"
                    ]
                )
            ].copy()

            test = df[
                df["month"].astype(str).str[:7].isin(
                    [
                        "2018-07",
                        "2018-08",
                        "2018-09",
                        "2018-10",
                        "2018-11",
                        "2018-12"
                    ]
                )
            ].copy()

        # ---------------------------------------------------------
        # Target event:
        # next-month Recall drops >= 10 percentage points
        # ---------------------------------------------------------

        test["next_recall_drop"] = (
            test["recall"] - test["next_recall"]
        )

        test["event"] = (
            test["next_recall_drop"] >= 0.10
        ).astype(int)

        # Last month cannot have next-month Recall
        test = test.dropna(
            subset=["next_recall"]
        ).copy()

        for experiment_name, active_signals in EXPERIMENTS.items():

            # -----------------------------------------------------
            # Calculate thresholds ONLY from calibration period
            # -----------------------------------------------------

            thresholds = {}

            for signal in active_signals:

                column = SIGNALS[signal]

                values = calibration[column].dropna()

                if signal == "Confidence":
                    # Lower confidence is abnormal
                    thresholds[signal] = values.quantile(0.25)

                else:
                    # Higher entropy/drift/shift is abnormal
                    thresholds[signal] = values.quantile(0.75)

            warnings = []

            for _, row in test.iterrows():

                abnormal_count = 0

                for signal in active_signals:

                    column = SIGNALS[signal]
                    threshold = thresholds[signal]

                    value = row[column]

                    if signal == "Confidence":

                        if value < threshold:
                            abnormal_count += 1

                    else:

                        if value > threshold:
                            abnormal_count += 1

                # Same basic rule as original framework:
                # warning if at least half of active signals
                # are abnormal.
                required = int(
                    np.ceil(len(active_signals) / 2)
                )

                warning = (
                    abnormal_count >= required
                )

                warnings.append(
                    int(warning)
                )

            test["warning"] = warnings

            # -----------------------------------------------------
            # Confusion matrix
            # -----------------------------------------------------

            tp = int(
                ((test["warning"] == 1) &
                 (test["event"] == 1)).sum()
            )

            fp = int(
                ((test["warning"] == 1) &
                 (test["event"] == 0)).sum()
            )

            tn = int(
                ((test["warning"] == 0) &
                 (test["event"] == 0)).sum()
            )

            fn = int(
                ((test["warning"] == 0) &
                 (test["event"] == 1)).sum()
            )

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
                2 * precision * recall /
                (precision + recall)
                if (precision + recall) > 0
                else 0
            )

            false_alarm_rate = (
                fp / (fp + tn)
                if (fp + tn) > 0
                else 0
            )

            accuracy = (
                (tp + tn) /
                (tp + tn + fp + fn)
                if (tp + tn + fp + fn) > 0
                else 0
            )

            rows.append({
                "Dataset": dataset,
                "Model": model,
                "Experiment": experiment_name,
                "Active Signals": ", ".join(active_signals),
                "Test Observations": len(test),
                "Events": int(test["event"].sum()),
                "Warnings": int(test["warning"].sum()),
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "False Alarm Rate": false_alarm_rate
            })


results = pd.DataFrame(rows)

output = os.path.join(
    RESULTS_DIR,
    "ablation_analysis_results.csv"
)

results.to_csv(
    output,
    index=False
)

print("=" * 100)
print("ABLATION ANALYSIS")
print("=" * 100)

print("\nSaved:")
print(output)

print("\nShape:")
print(results.shape)

print("\nResults:")
print(results.to_string(index=False))