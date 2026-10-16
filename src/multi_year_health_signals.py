import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ============================================================
# 1. SETTINGS
# ============================================================

MODEL_PATH = "results/frozen_model_2013_2014_2016.pkl"

REFERENCE_PATH = "data/2016/2016_test.parquet"

EVALUATION_YEARS = [2017, 2018, 2019, 2023, 2024]

# Use the same deterministic set of features for drift analysis
RANDOM_STATE = 42
N_DRIFT_FEATURES = 100

# ============================================================
# 2. LOAD FROZEN MODEL
# ============================================================

print("Loading frozen model...")

model = joblib.load(MODEL_PATH)

print("Frozen model loaded successfully.")

# ============================================================
# 3. LOAD REFERENCE DATA
# ============================================================

print("\nLoading 2016 reference data...")

reference_df = pd.read_parquet(REFERENCE_PATH)

feature_columns = [
    col for col in reference_df.columns
    if col.startswith("feat_")
]

print("Reference data:", reference_df.shape)
print("Number of ML features:", len(feature_columns))

# ------------------------------------------------------------
# Select 100 features for KS drift calculation
# ------------------------------------------------------------

rng = np.random.RandomState(RANDOM_STATE)

drift_features = sorted(
    rng.choice(
        feature_columns,
        size=min(N_DRIFT_FEATURES, len(feature_columns)),
        replace=False
    )
)

# ============================================================
# 4. REFERENCE MODEL HEALTH
# ============================================================

print("\nCalculating reference health signals...")

X_reference = reference_df[feature_columns]

reference_prob = model.predict_proba(X_reference)[:, 1]

reference_confidence = np.maximum(
    reference_prob,
    1 - reference_prob
)

reference_entropy = -(
    reference_prob * np.log2(reference_prob + 1e-12)
    + (1 - reference_prob) * np.log2(1 - reference_prob + 1e-12)
)

reference_prediction = (reference_prob >= 0.5).astype(int)

reference_malware_pct = reference_prediction.mean() * 100

reference_mean_confidence = reference_confidence.mean()
reference_low_confidence_pct = (
    (reference_confidence < 0.70).mean() * 100
)

reference_mean_entropy = reference_entropy.mean()
reference_high_entropy_pct = (
    (reference_entropy > 0.80).mean() * 100
)

print("\nREFERENCE HEALTH (2016 TEST)")
print("--------------------------------")
print(f"Mean confidence       : {reference_mean_confidence:.4f}")
print(f"Low confidence <0.70 : {reference_low_confidence_pct:.2f}%")
print(f"Mean entropy          : {reference_mean_entropy:.4f}")
print(f"High entropy >0.80    : {reference_high_entropy_pct:.2f}%")
print(f"Predicted malware     : {reference_malware_pct:.2f}%")

# ============================================================
# 5. FEATURE DRIFT FUNCTION
# ============================================================

def calculate_feature_drift(reference_data, current_data):
    """
    Compare reference and current feature distributions
    using the two-sample Kolmogorov-Smirnov test.
    """

    ks_values = []
    significant_count = 0

    for feature in drift_features:

        ref_values = reference_data[feature].dropna()
        current_values = current_data[feature].dropna()

        if len(ref_values) == 0 or len(current_values) == 0:
            continue

        ks_stat, p_value = ks_2samp(
            ref_values,
            current_values
        )

        ks_values.append(ks_stat)

        if p_value < 0.05:
            significant_count += 1

    if len(ks_values) == 0:
        return 0.0, 0.0, 0.0

    mean_ks = np.mean(ks_values)
    median_ks = np.median(ks_values)
    significant_pct = (
        significant_count / len(ks_values)
    ) * 100

    return mean_ks, median_ks, significant_pct


# ============================================================
# 6. EVALUATE EACH YEAR
# ============================================================

all_results = []

for year in EVALUATION_YEARS:

    print("\n")
    print("=" * 60)
    print(f"EVALUATING YEAR {year}")
    print("=" * 60)

    test_path = Path(
        f"data/{year}/{year}_test.parquet"
    )

    df = pd.read_parquet(test_path)

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    X = df[feature_columns]
    y_true = df["label"]

    print("Running predictions...")

    probability = model.predict_proba(X)[:, 1]

    prediction = (probability >= 0.5).astype(int)

    # --------------------------------------------------------
    # Model performance
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        prediction
    )

    precision = precision_score(
        y_true,
        prediction,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        prediction,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        prediction,
        zero_division=0
    )

    # --------------------------------------------------------
    # Process month by month
    # --------------------------------------------------------

    df["_probability"] = probability
    df["_prediction"] = prediction

    for month in sorted(df["year_month"].astype(str).unique()):

        month_mask = (
            df["year_month"].astype(str) == month
        )

        month_df = df.loc[month_mask]

        month_y_true = month_df["label"]
        month_prediction = month_df["_prediction"]
        month_probability = month_df["_probability"]

        # -----------------------------
        # Performance
        # -----------------------------

        month_accuracy = accuracy_score(
            month_y_true,
            month_prediction
        )

        month_precision = precision_score(
            month_y_true,
            month_prediction,
            zero_division=0
        )

        month_recall = recall_score(
            month_y_true,
            month_prediction,
            zero_division=0
        )

        month_f1 = f1_score(
            month_y_true,
            month_prediction,
            zero_division=0
        )

        # -----------------------------
        # Confidence
        # -----------------------------

        confidence = np.maximum(
            month_probability,
            1 - month_probability
        )

        mean_confidence = confidence.mean()

        low_confidence_pct = (
            (confidence < 0.70).mean() * 100
        )

        # -----------------------------
        # Entropy
        # -----------------------------

        entropy = -(
            month_probability * np.log2(
                month_probability + 1e-12
            )
            +
            (1 - month_probability) * np.log2(
                1 - month_probability + 1e-12
            )
        )

        mean_entropy = entropy.mean()

        high_entropy_pct = (
            (entropy > 0.80).mean() * 100
        )

        # -----------------------------
        # Prediction distribution shift
        # -----------------------------

        predicted_malware_pct = (
            month_prediction.mean() * 100
        )

        prediction_shift_pct = abs(
            predicted_malware_pct
            - reference_malware_pct
        )

        # -----------------------------
        # Feature drift
        # -----------------------------

        mean_ks, median_ks, significant_features_pct = (
            calculate_feature_drift(
                reference_df,
                month_df
            )
        )

        # -----------------------------
        # Store result
        # -----------------------------

        all_results.append({

            "month": month,

            "samples": len(month_df),

            "accuracy": month_accuracy,

            "precision": month_precision,

            "recall": month_recall,

            "f1": month_f1,

            "mean_confidence": mean_confidence,

            "low_confidence_pct": low_confidence_pct,

            "mean_entropy": mean_entropy,

            "high_entropy_pct": high_entropy_pct,

            "predicted_malware_pct": predicted_malware_pct,

            "prediction_shift_pct": prediction_shift_pct,

            "mean_ks": mean_ks,

            "median_ks": median_ks,

            "significant_features_pct":
                significant_features_pct
        })

        print(
            f"{month} | "
            f"F1={month_f1:.3f} | "
            f"Recall={month_recall:.3f} | "
            f"Confidence={mean_confidence:.3f} | "
            f"Entropy={mean_entropy:.3f} | "
            f"KS={mean_ks:.4f}"
        )

    del df

# ============================================================
# 7. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

Path("results").mkdir(
    exist_ok=True
)

output_path = (
    "results/multi_year_health_signals.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\n")
print("=" * 60)
print("MULTI-YEAR HEALTH SIGNAL ANALYSIS COMPLETE")
print("=" * 60)

print("\nTotal monthly observations:",
      len(results_df))

print("\nSaved:")
print(output_path)