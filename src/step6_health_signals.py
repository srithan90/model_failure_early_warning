import joblib
import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

MODEL_PATH = "results/frozen_model_2013_2014_2016.pkl"

REFERENCE_FILE = "data/2016/2016_test.parquet"

YEARS = [2017, 2018, 2019, 2023, 2024]


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(MODEL_PATH)

print("Frozen model loaded.")


# ============================================================
# LOAD REFERENCE DATA
# ============================================================

reference_df = pd.read_parquet(REFERENCE_FILE)

feature_names = model.feature_names_in_

X_reference = reference_df[feature_names]
y_reference = reference_df["label"]

reference_predictions = model.predict(X_reference)
reference_probabilities = model.predict_proba(X_reference)


# ============================================================
# REFERENCE SIGNALS
# ============================================================

reference_confidence = reference_probabilities.max(axis=1)

reference_entropy = -np.sum(
    reference_probabilities *
    np.log2(reference_probabilities + 1e-12),
    axis=1
)

reference_malware_rate = np.mean(reference_predictions == 1)

print("\nREFERENCE SIGNALS (2016)")
print("=" * 60)
print("Mean confidence:", reference_confidence.mean())
print("Mean entropy:", reference_entropy.mean())
print("Predicted malware %:", reference_malware_rate * 100)


# ============================================================
# PROCESS LATER YEARS
# ============================================================

results = []


for year in YEARS:

    print(f"\nProcessing {year}...")

    test_file = f"data/{year}/{year}_test.parquet"

    df = pd.read_parquet(test_file)

    X_test = df[feature_names]
    y_test = df["label"]

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)


    # --------------------------------------------------------
    # 1. CONFIDENCE
    # --------------------------------------------------------

    confidence = probabilities.max(axis=1)

    mean_confidence = confidence.mean()

    low_confidence_pct = np.mean(confidence < 0.70) * 100


    # --------------------------------------------------------
    # 2. ENTROPY
    # --------------------------------------------------------

    entropy = -np.sum(
        probabilities *
        np.log2(probabilities + 1e-12),
        axis=1
    )

    mean_entropy = entropy.mean()

    high_entropy_pct = np.mean(entropy > 0.80) * 100


    # --------------------------------------------------------
    # 3. FEATURE DRIFT — KS TEST
    # --------------------------------------------------------

    ks_values = []

    for feature in feature_names:

        reference_values = X_reference[feature]
        current_values = X_test[feature]

        ks_statistic, _ = ks_2samp(
            reference_values,
            current_values
        )

        ks_values.append(ks_statistic)

    ks_values = np.array(ks_values)

    mean_ks = ks_values.mean()

    median_ks = np.median(ks_values)

    significant_features_pct = np.mean(ks_values > 0.05) * 100


    # --------------------------------------------------------
    # 4. PREDICTION DISTRIBUTION SHIFT
    # --------------------------------------------------------

    current_malware_rate = np.mean(predictions == 1)

    prediction_shift_pct = abs(
        current_malware_rate -
        reference_malware_rate
    ) * 100


    # --------------------------------------------------------
    # STORE RESULTS
    # --------------------------------------------------------

    results.append({

        "year": year,

        "samples": len(X_test),

        "mean_confidence": mean_confidence,

        "low_confidence_pct": low_confidence_pct,

        "mean_entropy": mean_entropy,

        "high_entropy_pct": high_entropy_pct,

        "mean_ks": mean_ks,

        "median_ks": median_ks,

        "significant_features_pct":
            significant_features_pct,

        "predicted_malware_pct":
            current_malware_rate * 100,

        "prediction_shift_pct":
            prediction_shift_pct
    })


# ============================================================
# SAVE
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/step6_health_signals.csv",
    index=False
)


print("\n")
print("=" * 80)
print("HEALTH SIGNAL RESULTS")
print("=" * 80)

print(results_df.to_string(index=False))

print("\nSaved:")
print("results/step6_health_signals.csv")