import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# PATHS
# ============================================================

MODEL_FILE = Path(
    "results/bodmas_logistic_regression.pkl"
)

TRAIN_FILE = Path(
    "data/BODMAS/train_2019.npz"
)

DEPLOYMENT_FILE = Path(
    "data/BODMAS/deployment_2020.npz"
)

METADATA_FILE = Path(
    "data/BODMAS/deployment_2020_metadata.csv"
)

OUTPUT_FILE = Path(
    "results/bodmas_logistic_regression_monthly_monitoring.csv"
)


# ============================================================
# LOAD MODEL AND DATA
# ============================================================

print("Loading frozen Logistic Regression...")

model = joblib.load(MODEL_FILE)

train = np.load(TRAIN_FILE)
deployment = np.load(DEPLOYMENT_FILE)

X_reference = train["X"]
X_deployment = deployment["X"]
y_deployment = deployment["y"]

metadata = pd.read_csv(METADATA_FILE)

metadata["timestamp"] = pd.to_datetime(
    metadata["timestamp"],
    format="mixed",
    errors="coerce",
    utc=True
)

print("Reference samples:", len(X_reference))
print("Deployment samples:", len(X_deployment))
print("Features:", X_deployment.shape[1])


# ============================================================
# REFERENCE STATISTICS
# ============================================================

print("\nCalculating reference statistics...")

reference_proba = model.predict_proba(
    X_reference
)[:, 1]

reference_pred = (
    reference_proba >= 0.5
).astype(int)

reference_malware_pct = (
    np.mean(reference_pred == 1) * 100
)

reference_confidence = np.maximum(
    reference_proba,
    1 - reference_proba
).mean()


def binary_entropy(probabilities):

    probabilities = np.clip(
        probabilities,
        1e-10,
        1 - 1e-10
    )

    return -(
        probabilities * np.log2(probabilities)
        + (1 - probabilities)
        * np.log2(1 - probabilities)
    )


reference_entropy = binary_entropy(
    reference_proba
).mean()


print(
    f"Reference prediction malware %: "
    f"{reference_malware_pct:.4f}"
)

print(
    f"Reference mean confidence: "
    f"{reference_confidence:.4f}"
)

print(
    f"Reference mean entropy: "
    f"{reference_entropy:.4f}"
)


# ============================================================
# MONTHLY MONITORING
# ============================================================

metadata["year_month"] = (
    metadata["timestamp"]
    .dt.to_period("M")
    .astype(str)
)

months = sorted(
    metadata["year_month"]
    .dropna()
    .unique()
)

results = []


for month in months:

    print(f"\nProcessing {month}...")

    mask = (
        metadata["year_month"] == month
    ).values

    X_month = X_deployment[mask]
    y_month = y_deployment[mask]

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        X_month
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    # --------------------------------------------------------
    # Performance
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    confidence = np.maximum(
        probabilities,
        1 - probabilities
    )

    mean_confidence = confidence.mean()

    low_confidence_pct = (
        np.mean(confidence < 0.70) * 100
    )

    # --------------------------------------------------------
    # Entropy
    # --------------------------------------------------------

    entropy = binary_entropy(
        probabilities
    )

    mean_entropy = entropy.mean()

    high_entropy_pct = (
        np.mean(entropy > 0.80) * 100
    )

    # --------------------------------------------------------
    # Prediction distribution shift
    # --------------------------------------------------------

    predicted_malware_pct = (
        np.mean(predictions == 1) * 100
    )

    prediction_shift_pct = abs(
        predicted_malware_pct
        - reference_malware_pct
    )

    # --------------------------------------------------------
    # Feature drift
    # --------------------------------------------------------

    ks_values = []

    for feature_index in range(
        X_deployment.shape[1]
    ):

        reference_feature = (
            X_reference[:, feature_index]
        )

        current_feature = (
            X_month[:, feature_index]
        )

        ks_stat, _ = ks_2samp(
            reference_feature,
            current_feature
        )

        ks_values.append(
            ks_stat
        )

    ks_values = np.asarray(
        ks_values
    )

    mean_ks = ks_values.mean()

    median_ks = np.median(
        ks_values
    )

    significant_features_pct = (
        np.mean(ks_values > 0.05) * 100
    )

    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    results.append(
        {
            "month": month,
            "samples": len(X_month),

            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,

            "mean_confidence":
                mean_confidence,

            "low_confidence_pct":
                low_confidence_pct,

            "mean_entropy":
                mean_entropy,

            "high_entropy_pct":
                high_entropy_pct,

            "predicted_malware_pct":
                predicted_malware_pct,

            "prediction_shift_pct":
                prediction_shift_pct,

            "mean_ks":
                mean_ks,

            "median_ks":
                median_ks,

            "significant_features_pct":
                significant_features_pct,
        }
    )

    print(
        f"Samples={len(X_month)}, "
        f"Recall={recall:.4f}, "
        f"F1={f1:.4f}, "
        f"Confidence={mean_confidence:.4f}, "
        f"Entropy={mean_entropy:.4f}, "
        f"KS={mean_ks:.4f}, "
        f"Prediction shift="
        f"{prediction_shift_pct:.2f}%"
    )


# ============================================================
# SAVE
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n" + "=" * 70)
print("BODMAS + LOGISTIC REGRESSION MONTHLY MONITORING COMPLETED")
print("=" * 70)

print(
    f"\nSaved to:\n{OUTPUT_FILE}"
)

print("\nResults:")
print(
    results_df.to_string(
        index=False
    )
)