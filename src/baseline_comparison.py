import os
import pandas as pd
from scipy.stats import pearsonr, spearmanr

RESULTS_DIR = "results"

datasets = {
    "LAMDA": [
    "multi_year_health_signals.csv",
    "lamda_logistic_regression_monthly_monitoring.csv",
    "lamda_xgboost_monthly_monitoring.csv",
    "lamda_lightgbm_monthly_monitoring.csv",
],
    "BODMAS": [
        "bodmas_random_forest_monthly_monitoring.csv",
        "bodmas_logistic_regression_monthly_monitoring.csv",
        "bodmas_xgboost_monthly_monitoring.csv",
        "bodmas_lightgbm_monthly_monitoring.csv",
    ],
    "EMBER": [
        "ember_random_forest_monthly_monitoring.csv",
        "ember_logistic_regression_monthly_monitoring.csv",
        "ember_xgboost_monthly_monitoring.csv",
        "ember_lightgbm_monthly_monitoring.csv",
    ]
}

signals = {
    "Confidence": "mean_confidence",
    "Entropy": "mean_entropy",
    "Feature Drift": "mean_ks",
    "Prediction Shift": "prediction_shift_pct"
}

rows = []

for dataset, filenames in datasets.items():

    for filename in filenames:

        path = os.path.join(RESULTS_DIR, filename)

        if not os.path.exists(path):
            print(f"WARNING: Missing {path}")
            continue

        df = pd.read_csv(path)

        # Sort chronologically
        df = df.sort_values("month").reset_index(drop=True)

        # Create next-month Recall
        df["next_recall"] = df["recall"].shift(-1)

        model_name = filename.replace(
            f"{dataset.lower()}_", ""
        ).replace(
            "_monthly_monitoring.csv", ""
        )

        model_name = model_name.replace("_", " ").title()

        for signal_name, column in signals.items():

            if column not in df.columns:
                print(f"WARNING: {column} not found in {filename}")
                continue

            temp = df[[column, "next_recall"]].dropna()

            if len(temp) < 3:
                continue

            pearson_r, pearson_p = pearsonr(
                temp[column],
                temp["next_recall"]
            )

            spearman_r, spearman_p = spearmanr(
                temp[column],
                temp["next_recall"]
            )

            rows.append({
                "Dataset": dataset,
                "Model": model_name,
                "Signal": signal_name,
                "Observations": len(temp),
                "Pearson r": pearson_r,
                "Pearson p": pearson_p,
                "Spearman r": spearman_r,
                "Spearman p": spearman_p
            })


baseline = pd.DataFrame(rows)

output = os.path.join(
    RESULTS_DIR,
    "baseline_individual_signals.csv"
)

baseline.to_csv(output, index=False)

print("=" * 80)
print("BASELINE COMPARISON — INDIVIDUAL SIGNALS")
print("=" * 80)

print("\nSaved:")
print(output)

print("\nShape:")
print(baseline.shape)

print("\nResults:")
print(baseline.to_string(index=False))