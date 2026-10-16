from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_FILE = Path(
    "results/bodmas_lightgbm.pkl"
)

REFERENCE_FILE = Path(
    "data/BODMAS/train_2019.npz"
)

DEPLOYMENT_FILE = Path(
    "data/BODMAS/deployment_2020.npz"
)

METADATA_FILE = Path(
    "data/BODMAS/deployment_2020_metadata.csv"
)

OUTPUT_FILE = Path(
    "results/bodmas_lightgbm_monthly_monitoring.csv"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading frozen LightGBM...")

model = joblib.load(MODEL_FILE)


# ============================================================
# LOAD REFERENCE DATA
# ============================================================

reference = np.load(REFERENCE_FILE)

X_ref = reference["X"]
y_ref = reference["y"]


# ============================================================
# LOAD DEPLOYMENT DATA
# ============================================================

deployment = np.load(DEPLOYMENT_FILE)

X_deploy = deployment["X"]
y_deploy = deployment["y"]


print(
    f"Reference samples: {X_ref.shape[0]}"
)

print(
    f"Deployment samples: {X_deploy.shape[0]}"
)

print(
    f"Features: {X_deploy.shape[1]}"
)


# ============================================================
# LOAD METADATA
# ============================================================

metadata = pd.read_csv(
    METADATA_FILE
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


# ============================================================
# REFERENCE PREDICTIONS
# ============================================================

print("\nCalculating reference statistics...")

ref_pred = model.predict(X_ref)

ref_proba = model.predict_proba(X_ref)

ref_confidence = np.max(
    ref_proba,
    axis=1
)

ref_entropy = -np.sum(
    ref_proba * np.log(
        np.clip(ref_proba, 1e-12, 1.0)
    ),
    axis=1
)

ref_pred_malware_pct = (
    np.mean(ref_pred == 1) * 100
)

ref_mean_confidence = (
    np.mean(ref_confidence)
)

ref_mean_entropy = (
    np.mean(ref_entropy)
)


print(
    f"Reference prediction malware %: "
    f"{ref_pred_malware_pct:.4f}"
)

print(
    f"Reference mean confidence: "
    f"{ref_mean_confidence:.4f}"
)

print(
    f"Reference mean entropy: "
    f"{ref_mean_entropy:.4f}"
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
    # Select month
    # --------------------------------------------------------

    mask = (
        metadata["month"] == month
    )

    indices = np.where(
        mask.values
    )[0]

    if len(indices) == 0:
        continue


    X_month = X_deploy[
        indices
    ]

    y_month = y_deploy[
        indices
    ]


    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    y_pred = model.predict(
        X_month
    )

    probabilities = model.predict_proba(
        X_month
    )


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

    confidence = np.max(
        probabilities,
        axis=1
    )

    mean_confidence = np.mean(
        confidence
    )

    low_confidence_pct = (
        np.mean(confidence < 0.70)
        * 100
    )


    # --------------------------------------------------------
    # Prediction entropy
    # --------------------------------------------------------

    entropy = -np.sum(
        probabilities
        * np.log(
            np.clip(
                probabilities,
                1e-12,
                1.0
            )
        ),
        axis=1
    )

    mean_entropy = np.mean(
        entropy
    )

    high_entropy_pct = (
        np.mean(entropy > 0.80)
        * 100
    )


    # --------------------------------------------------------
    # Prediction distribution shift
    # --------------------------------------------------------

    predicted_malware_pct = (
        np.mean(y_pred == 1)
        * 100
    )

    prediction_shift_pct = abs(
        predicted_malware_pct
        - ref_pred_malware_pct
    )


    # --------------------------------------------------------
    # Feature-level drift
    # --------------------------------------------------------

    ks_values = []

    for feature_index in range(
        X_month.shape[1]
    ):

        ref_feature = X_ref[
            :,
            feature_index
        ]

        month_feature = X_month[
            :,
            feature_index
        ]

        try:

            ks_stat = ks_2samp(
                ref_feature,
                month_feature
            ).statistic

        except Exception:

            ks_stat = 0.0


        ks_values.append(
            ks_stat
        )


    ks_values = np.array(
        ks_values
    )


    mean_ks = np.mean(
        ks_values
    )

    median_ks = np.median(
        ks_values
    )

    significant_features_pct = (
        np.mean(ks_values > 0.10)
        * 100
    )


    # --------------------------------------------------------
    # Store result
    # --------------------------------------------------------

    results.append(
        {
            "month": month,
            "samples": len(indices),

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
        f"Samples={len(indices)}, "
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
# DISPLAY
# ============================================================

print("\n" + "=" * 70)

print(
    "BODMAS + LIGHTGBM MONTHLY MONITORING COMPLETED"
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