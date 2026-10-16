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
# FILES
# ============================================================

MODEL_FILE = Path(
    "results/bodmas_xgboost.pkl"
)

TRAIN_FILE = Path(
    "data/BODMAS/train_2019.npz"
)

DEPLOYMENT_FILE = Path(
    "data/BODMAS/deployment_2020.npz"
)

OUTPUT_FILE = Path(
    "results/bodmas_xgboost_monthly_monitoring.csv"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading frozen XGBoost...")

model = joblib.load(MODEL_FILE)


# ============================================================
# LOAD TRAINING DATA
# ============================================================

train_data = np.load(TRAIN_FILE)

X_reference = train_data["X"]
y_reference = train_data["y"]


# ============================================================
# LOAD DEPLOYMENT DATA
# ============================================================

deployment_data = np.load(DEPLOYMENT_FILE)

X_deployment = deployment_data["X"]
y_deployment = deployment_data["y"]


print(
    f"Reference samples: {X_reference.shape[0]}"
)

print(
    f"Deployment samples: {X_deployment.shape[0]}"
)

print(
    f"Features: {X_reference.shape[1]}"
)


# ============================================================
# REFERENCE STATISTICS
# ============================================================

print("\nCalculating reference statistics...")


# Reference predictions
reference_pred = model.predict(
    X_reference
).astype(int)


reference_prob = model.predict_proba(
    X_reference
)[:, 1]


# ------------------------------------------------------------
# Confidence
# ------------------------------------------------------------

reference_confidence = np.maximum(
    reference_prob,
    1 - reference_prob
)


reference_mean_confidence = (
    reference_confidence.mean()
)


# ------------------------------------------------------------
# Entropy
# ------------------------------------------------------------

eps = 1e-12

reference_entropy = -(
    reference_prob * np.log2(
        reference_prob + eps
    )
    +
    (1 - reference_prob)
    * np.log2(
        1 - reference_prob + eps
    )
)


reference_mean_entropy = (
    reference_entropy.mean()
)


# ------------------------------------------------------------
# Prediction distribution
# ------------------------------------------------------------

reference_malware_pct = (
    reference_pred.mean() * 100
)


print(
    f"Reference prediction malware %: "
    f"{reference_malware_pct:.4f}"
)

print(
    f"Reference mean confidence: "
    f"{reference_mean_confidence:.4f}"
)

print(
    f"Reference mean entropy: "
    f"{reference_mean_entropy:.4f}"
)


# ============================================================
# MONTH INFORMATION
# ============================================================

# We already know the deployment metadata contains timestamps.
# Load metadata to assign every sample to a month.

metadata_file = Path(
    "data/BODMAS/deployment_2020_metadata.csv"
)

metadata = pd.read_csv(
    metadata_file
)


metadata["timestamp"] = pd.to_datetime(
    metadata["timestamp"],
    format="mixed",
    errors="coerce",
    utc=True
)


metadata["month"] = (
    metadata["timestamp"]
    .dt.to_period("M")
    .astype(str)
)


# Make sure the number of rows matches the deployment data.

if len(metadata) != len(X_deployment):

    raise ValueError(
        "Metadata rows do not match deployment samples."
    )


# ============================================================
# MONTHLY MONITORING
# ============================================================

results = []


months = sorted(
    metadata["month"].dropna().unique()
)


for month in months:

    print(
        f"\nProcessing {month}..."
    )


    # --------------------------------------------------------
    # Select monthly data
    # --------------------------------------------------------

    indices = (
        metadata["month"] == month
    ).to_numpy()


    X_month = X_deployment[indices]

    y_month = y_deployment[indices]


    if len(X_month) == 0:

        continue


    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    y_pred = model.predict(
        X_month
    ).astype(int)


    probabilities = model.predict_proba(
        X_month
    )[:, 1]


    # --------------------------------------------------------
    # Performance metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_month,
        y_pred
    )


    precision = precision_score(
        y_month,
        y_pred,
        zero_division=0
    )


    recall = recall_score(
        y_month,
        y_pred,
        zero_division=0
    )


    f1 = f1_score(
        y_month,
        y_pred,
        zero_division=0
    )


    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    confidence = np.maximum(
        probabilities,
        1 - probabilities
    )


    mean_confidence = (
        confidence.mean()
    )


    low_confidence_pct = (
        (confidence < 0.70).mean()
        * 100
    )


    # --------------------------------------------------------
    # Entropy
    # --------------------------------------------------------

    entropy = -(
        probabilities
        * np.log2(
            probabilities + eps
        )
        +
        (1 - probabilities)
        * np.log2(
            1 - probabilities + eps
        )
    )


    mean_entropy = (
        entropy.mean()
    )


    high_entropy_pct = (
        (entropy > 0.80).mean()
        * 100
    )


    # --------------------------------------------------------
    # Prediction distribution
    # --------------------------------------------------------

    predicted_malware_pct = (
        y_pred.mean() * 100
    )


    prediction_shift_pct = abs(
        predicted_malware_pct
        - reference_malware_pct
    )


    # --------------------------------------------------------
    # Feature-level KS drift
    # --------------------------------------------------------

    ks_values = []


    for feature_index in range(
        X_reference.shape[1]
    ):

        reference_feature = (
            X_reference[:, feature_index]
        )

        month_feature = (
            X_month[:, feature_index]
        )


        ks_statistic, _ = ks_2samp(
            reference_feature,
            month_feature
        )


        ks_values.append(
            ks_statistic
        )


    ks_values = np.asarray(
        ks_values
    )


    mean_ks = (
        ks_values.mean()
    )


    median_ks = (
        np.median(ks_values)
    )


    significant_features_pct = (
        (ks_values > 0.05).mean()
        * 100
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
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)


OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)


results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)

print(
    "BODMAS + XGBOOST MONTHLY MONITORING COMPLETED"
)

print("=" * 70)

print("\nSaved to:")

print(OUTPUT_FILE)

print("\nResults:")

print(
    results_df.to_string(
        index=False
    )
)