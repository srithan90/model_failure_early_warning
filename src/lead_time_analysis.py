import os
import pandas as pd
from scipy.stats import pearsonr, spearmanr

RESULTS_DIR = "results"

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

SIGNALS = {
    "Confidence": "mean_confidence",
    "Entropy": "mean_entropy",
    "Feature Drift": "mean_ks",
    "Prediction Shift": "prediction_shift_pct"
}

rows = []

for dataset, model_files in MODELS.items():

    for model, filename in model_files.items():

        path = os.path.join(RESULTS_DIR, filename)

        if not os.path.exists(path):
            print(f"WARNING: Missing {path}")
            continue

        df = pd.read_csv(path)

        # Sort chronologically
        df = df.sort_values("month").reset_index(drop=True)

        for signal_name, signal_column in SIGNALS.items():

            for lead_months in [1, 2]:

                # Future Recall
                df["future_recall"] = (
                    df["recall"].shift(-lead_months)
                )

                temp = df[
                    [signal_column, "future_recall"]
                ].dropna()

                if len(temp) < 3:
                    continue

                pearson_r, pearson_p = pearsonr(
                    temp[signal_column],
                    temp["future_recall"]
                )

                spearman_r, spearman_p = spearmanr(
                    temp[signal_column],
                    temp["future_recall"]
                )

                rows.append({
                    "Dataset": dataset,
                    "Model": model,
                    "Signal": signal_name,
                    "Lead Months": lead_months,
                    "Observations": len(temp),
                    "Pearson r": pearson_r,
                    "Pearson p": pearson_p,
                    "Spearman r": spearman_r,
                    "Spearman p": spearman_p
                })


results = pd.DataFrame(rows)

output = os.path.join(
    RESULTS_DIR,
    "lead_time_analysis.csv"
)

results.to_csv(
    output,
    index=False
)

print("=" * 100)
print("LEAD-TIME ANALYSIS")
print("=" * 100)

print("\nSaved:")
print(output)

print("\nShape:")
print(results.shape)

print("\nResults:")
print(results.to_string(index=False))