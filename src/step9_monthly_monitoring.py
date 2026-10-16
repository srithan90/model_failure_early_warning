import joblib
import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


MODEL_PATH = "results/frozen_model_2013_2014_2016.pkl"

REFERENCE_FILE = "data/2016/2016_test.parquet"

YEARS = [2017, 2018, 2019, 2023, 2024]

OUTPUT = "results/step9_monthly_monitoring.csv"


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(MODEL_PATH)

feature_names = model.feature_names_in_

print("Frozen model loaded.")
print("Features:", len(feature_names))


# ============================================================
# LOAD 2016 REFERENCE
# ============================================================

reference_df = pd.read_parquet(REFERENCE_FILE)

X_reference = reference_df[feature_names]

reference_predictions = model.predict(X_reference)

reference_probabilities = model.predict_proba(X_reference)

reference_confidence = reference_probabilities.max(axis=1)

reference_entropy = -np.sum(
    reference_probabilities *
    np.log2(reference_probabilities + 1e-12),
    axis=1
)

reference_malware_rate = np.mean(
    reference_predictions == 1
)

print("\n2016 REFERENCE")
print("=" * 60)
print("Mean confidence:", reference_confidence.mean())
print("Mean entropy:", reference_entropy.mean())
print("Predicted malware %:", reference_malware_rate * 100)


# ============================================================
# PROCESS MONTHS
# ============================================================

results = []


for year in YEARS:

    print(f"\nLoading {year}...")

    file = f"data/{year}/{year}_test.parquet"

    df = pd.read_parquet(file)

    # Check that monthly information exists
    if "year_month" not in df.columns:
        raise ValueError(
            f"year_month column not found in {file}"
        )

    months = sorted(
        df["year_month"].dropna().unique()
    )

    print("Months found:", len(months))


    for month in months:

        monthly_df = df[
            df["year_month"] == month
        ]

        X_month = monthly_df[feature_names]

        y_month = monthly_df["label"]


        # ====================================================
        # PREDICTIONS
        # ====================================================

        predictions = model.predict(X_month)

        probabilities = model.predict_proba(X_month)


        # ====================================================
        # PERFORMANCE
        # ====================================================

        accuracy = accuracy_score(
            y_month,
            predictions
        )

        precision = precision_score(
            y_month,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_month,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_month,
            predictions,
            zero_division=0
        )


        # ====================================================
        # CONFIDENCE
        # ====================================================

        confidence = probabilities.max(axis=1)

        mean_confidence = confidence.mean()

        low_confidence_pct = (
            np.mean(confidence < 0.70) * 100
        )


        # ====================================================
        # ENTROPY
        # ====================================================

        entropy = -np.sum(
            probabilities *
            np.log2(probabilities + 1e-12),
            axis=1
        )

        mean_entropy = entropy.mean()

        high_entropy_pct = (
            np.mean(entropy > 0.80) * 100
        )


        # ====================================================
        # FEATURE DRIFT
        # ====================================================

        ks_values = []

        for feature in feature_names:

            reference_values = X_reference[feature]

            current_values = X_month[feature]

            ks_statistic, _ = ks_2samp(
                reference_values,
                current_values
            )

            ks_values.append(ks_statistic)


        ks_values = np.array(ks_values)

        mean_ks = ks_values.mean()

        median_ks = np.median(ks_values)

        significant_features_pct = (
            np.mean(ks_values > 0.05) * 100
        )


        # ====================================================
        # PREDICTION SHIFT
        # ====================================================

        current_malware_rate = np.mean(
            predictions == 1
        )

        prediction_shift_pct = abs(
            current_malware_rate -
            reference_malware_rate
        ) * 100


        # ====================================================
        # SAVE MONTH
        # ====================================================

        results.append({

            "month": month,

            "year": year,

            "samples": len(monthly_df),

            "accuracy": accuracy,

            "precision": precision,

            "recall": recall,

            "f1": f1,

            "mean_confidence": mean_confidence,

            "low_confidence_pct":
                low_confidence_pct,

            "mean_entropy": mean_entropy,

            "high_entropy_pct":
                high_entropy_pct,

            "predicted_malware_pct":
                current_malware_rate * 100,

            "prediction_shift_pct":
                prediction_shift_pct,

            "mean_ks": mean_ks,

            "median_ks": median_ks,

            "significant_features_pct":
                significant_features_pct
        })

        print(
            f"{year}-{month}: "
            f"samples={len(monthly_df)}, "
            f"recall={recall:.3f}, "
            f"F1={f1:.3f}, "
            f"KS={mean_ks:.4f}"
        )


# ============================================================
# SAVE RESULTS
# ============================================================

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    ["year", "month"]
)

result_df.to_csv(
    OUTPUT,
    index=False
)


print("\n")
print("=" * 80)
print("MONTHLY MONITORING COMPLETE")
print("=" * 80)

print("Total monthly observations:", len(result_df))

print("\nSaved:")
print(OUTPUT)