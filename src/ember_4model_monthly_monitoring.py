import os
import time
import joblib
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# PATHS
# ============================================================

DATA_DIR = "data/EMBER/working"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("EMBER 4-MODEL MONTHLY MONITORING")
print("=" * 70)

print("\nLoading data...")

X_reference = np.load(
    os.path.join(DATA_DIR, "X_reference.npy")
)

y_reference = np.load(
    os.path.join(DATA_DIR, "y_reference.npy")
)

X_deployment = np.load(
    os.path.join(DATA_DIR, "X_deployment.npy")
)

y_deployment = np.load(
    os.path.join(DATA_DIR, "y_deployment.npy")
)

metadata = pd.read_csv(
    os.path.join(DATA_DIR, "metadata.csv")
)

print("Reference:", X_reference.shape)
print("Deployment:", X_deployment.shape)
print("Metadata:", metadata.shape)


# ============================================================
# MONTH INFORMATION
# ============================================================

metadata["appeared"] = metadata["appeared"].astype(str)

# Use deployment rows only
deployment_meta = metadata[
    metadata["period"] == "deployment"
].copy()

deployment_meta["month"] = deployment_meta["appeared"]

print("\nDeployment months:")
print(deployment_meta["month"].value_counts().sort_index())


# Safety check
assert len(deployment_meta) == len(X_deployment), (
    f"Metadata rows ({len(deployment_meta)}) "
    f"do not match deployment samples ({len(X_deployment)})"
)


# ============================================================
# MONTH INDEX
# ============================================================

deployment_meta = deployment_meta.reset_index(drop=True)

months = sorted(
    deployment_meta["month"].unique()
)

print("\nMonths to monitor:")
for month in months:
    count = (deployment_meta["month"] == month).sum()
    print(f"{month}: {count} samples")


# ============================================================
# REFERENCE FEATURE DRIFT BASELINE
# ============================================================

print("\n" + "=" * 70)
print("CALCULATING FEATURE DRIFT")
print("=" * 70)

print("\nFeature drift is calculated once per month")
print("because it is independent of the ML model.")

feature_drift_results = []


for month in months:

    print(f"\nProcessing feature drift: {month}")

    mask = deployment_meta["month"].values == month

    X_month = X_deployment[mask]

    ks_values = []
    significant = 0

    start = time.time()

    for feature_idx in range(X_reference.shape[1]):

        ref_feature = X_reference[:, feature_idx]
        month_feature = X_month[:, feature_idx]

        try:
            stat, p_value = ks_2samp(
                ref_feature,
                month_feature
            )

            ks_values.append(stat)

            if p_value < 0.05:
                significant += 1

        except Exception:
            ks_values.append(np.nan)

    ks_values = np.array(ks_values)

    elapsed = time.time() - start

    mean_ks = np.nanmean(ks_values)
    median_ks = np.nanmedian(ks_values)
    significant_pct = (
        significant / len(ks_values)
    ) * 100

    print(
        f"Mean KS: {mean_ks:.6f} | "
        f"Median KS: {median_ks:.6f} | "
        f"Significant: {significant_pct:.2f}% | "
        f"Time: {elapsed:.2f}s"
    )

    feature_drift_results.append({
        "month": month,
        "mean_ks": mean_ks,
        "median_ks": median_ks,
        "significant_features_pct": significant_pct
    })


feature_drift_df = pd.DataFrame(
    feature_drift_results
)


# ============================================================
# SAVE FEATURE DRIFT
# ============================================================

feature_drift_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "ember_feature_drift_monthly.csv"
    ),
    index=False
)

print("\nFeature drift saved.")


# ============================================================
# MODELS
# ============================================================

models = {
    "random_forest": "results/ember_random_forest.pkl",
    "logistic_regression": "results/ember_logistic_regression.pkl",
    "xgboost": "results/ember_xgboost.pkl",
    "lightgbm": "results/ember_lightgbm.pkl"
}


# ============================================================
# MONITOR EACH MODEL
# ============================================================

all_results = []


for model_name, model_path in models.items():

    print("\n" + "=" * 70)
    print(f"MODEL: {model_name.upper()}")
    print("=" * 70)

    print(f"Loading: {model_path}")

    model = joblib.load(model_path)


    # --------------------------------------------------------
    # REFERENCE PREDICTIONS
    # --------------------------------------------------------

    print("Calculating reference predictions...")

    ref_prob = model.predict_proba(
        X_reference
    )[:, 1]

    ref_pred = (
        ref_prob >= 0.5
    ).astype(int)

    ref_confidence = np.maximum(
        ref_prob,
        1 - ref_prob
    )

    # Binary entropy
    ref_entropy = -(
        ref_prob * np.log2(
            np.clip(ref_prob, 1e-12, 1)
        )
        +
        (1 - ref_prob) * np.log2(
            np.clip(1 - ref_prob, 1e-12, 1)
        )
    )

    reference_pred_malware_pct = (
        np.mean(ref_pred) * 100
    )

    reference_confidence = np.mean(
        ref_confidence
    )

    reference_entropy = np.mean(
        ref_entropy
    )

    reference_accuracy = accuracy_score(
        y_reference,
        ref_pred
    )

    reference_precision = precision_score(
        y_reference,
        ref_pred,
        zero_division=0
    )

    reference_recall = recall_score(
        y_reference,
        ref_pred,
        zero_division=0
    )

    reference_f1 = f1_score(
        y_reference,
        ref_pred,
        zero_division=0
    )

    print("\nReference baseline:")
    print(
        f"Accuracy: {reference_accuracy:.4f}"
    )
    print(
        f"Precision: {reference_precision:.4f}"
    )
    print(
        f"Recall: {reference_recall:.4f}"
    )
    print(
        f"F1: {reference_f1:.4f}"
    )
    print(
        f"Mean confidence: "
        f"{reference_confidence:.4f}"
    )
    print(
        f"Mean entropy: "
        f"{reference_entropy:.4f}"
    )
    print(
        f"Predicted malware: "
        f"{reference_pred_malware_pct:.2f}%"
    )


    # --------------------------------------------------------
    # MONTHLY MONITORING
    # --------------------------------------------------------

    model_results = []


    for month in months:

        print(f"\nMonitoring {month}...")

        mask = (
            deployment_meta["month"].values
            == month
        )

        X_month = X_deployment[mask]
        y_month = y_deployment[mask]

        # -----------------------------------------------
        # Predictions
        # -----------------------------------------------

        prob = model.predict_proba(
            X_month
        )[:, 1]

        pred = (
            prob >= 0.5
        ).astype(int)


        # -----------------------------------------------
        # Performance
        # -----------------------------------------------

        accuracy = accuracy_score(
            y_month,
            pred
        )

        precision = precision_score(
            y_month,
            pred,
            zero_division=0
        )

        recall = recall_score(
            y_month,
            pred,
            zero_division=0
        )

        f1 = f1_score(
            y_month,
            pred,
            zero_division=0
        )


        # -----------------------------------------------
        # Confidence
        # -----------------------------------------------

        confidence = np.maximum(
            prob,
            1 - prob
        )

        mean_confidence = np.mean(
            confidence
        )

        low_confidence_pct = (
            np.mean(
                confidence < 0.5
            ) * 100
        )


        # -----------------------------------------------
        # Entropy
        # -----------------------------------------------

        entropy = -(
            prob * np.log2(
                np.clip(prob, 1e-12, 1)
            )
            +
            (1 - prob) * np.log2(
                np.clip(1 - prob, 1e-12, 1)
            )
        )

        mean_entropy = np.mean(
            entropy
        )

        high_entropy_pct = (
            np.mean(
                entropy > 0.5
            ) * 100
        )


        # -----------------------------------------------
        # Prediction distribution
        # -----------------------------------------------

        predicted_malware_pct = (
            np.mean(pred) * 100
        )

        prediction_shift_pct = abs(
            predicted_malware_pct
            -
            reference_pred_malware_pct
        )


        # -----------------------------------------------
        # Feature drift
        # -----------------------------------------------

        drift_row = feature_drift_df[
            feature_drift_df["month"] == month
        ].iloc[0]


        # -----------------------------------------------
        # Store
        # -----------------------------------------------

        result = {
            "model": model_name,
            "month": month,
            "samples": len(y_month),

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
                predicted_malware_pct,

            "prediction_shift_pct":
                prediction_shift_pct,

            "mean_ks":
                drift_row["mean_ks"],

            "median_ks":
                drift_row["median_ks"],

            "significant_features_pct":
                drift_row[
                    "significant_features_pct"
                ],

            "reference_confidence":
                reference_confidence,

            "reference_entropy":
                reference_entropy,

            "reference_predicted_malware_pct":
                reference_pred_malware_pct
        }

        model_results.append(result)
        all_results.append(result)

        print(
            f"Recall={recall:.4f}, "
            f"F1={f1:.4f}, "
            f"Confidence={mean_confidence:.4f}, "
            f"Entropy={mean_entropy:.4f}, "
            f"KS={drift_row['mean_ks']:.4f}, "
            f"Shift={prediction_shift_pct:.2f}%"
        )


    # ========================================================
    # SAVE MODEL CSV
    # ========================================================

    model_df = pd.DataFrame(
        model_results
    )

    output_file = os.path.join(
        RESULTS_DIR,
        f"ember_{model_name}_monthly_monitoring.csv"
    )

    model_df.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nSaved: {output_file}"
    )


# ============================================================
# COMBINED CSV
# ============================================================

all_df = pd.DataFrame(
    all_results
)

combined_file = os.path.join(
    RESULTS_DIR,
    "ember_4model_monthly_monitoring.csv"
)

all_df.to_csv(
    combined_file,
    index=False
)


# ============================================================
# FINAL DISPLAY
# ============================================================

print("\n" + "=" * 70)
print("EMBER MONITORING COMPLETE")
print("=" * 70)

print(
    "\nCombined file:"
)
print(combined_file)

print("\nMonthly performance:")

print(
    all_df[
        [
            "model",
            "month",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "mean_confidence",
            "mean_entropy",
            "mean_ks",
            "prediction_shift_pct"
        ]
    ].to_string(index=False)
)

print("\nDone.")