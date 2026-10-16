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
    "results/lamda_logistic_regression.pkl"
)

REFERENCE_FILE = Path(
    "data/2016/2016_test.parquet"
)

DEPLOYMENT_FILES = [
    Path("data/2017/2017_test.parquet"),
    Path("data/2018/2018_test.parquet"),
    Path("data/2019/2019_test.parquet"),
    Path("data/2023/2023_test.parquet"),
    Path("data/2024/2024_test.parquet"),
]

OUTPUT_FILE = Path(
    "results/lamda_logistic_regression_monthly_monitoring.csv"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading frozen LAMDA Logistic Regression...")

model = joblib.load(MODEL_FILE)


# ============================================================
# LOAD REFERENCE DATA
# ============================================================

print("\nLoading LAMDA 2016 reference data...")

reference_df = pd.read_parquet(
    REFERENCE_FILE
)

feature_columns = [
    col for col in reference_df.columns
    if col.startswith("feat_")
]

X_reference = reference_df[feature_columns]

y_reference = reference_df["label"]


print(
    f"Reference samples: {len(X_reference)}"
)

print(
    f"Features: {len(feature_columns)}"
)


# ============================================================
# LOAD DEPLOYMENT DATA
# ============================================================

deployment_parts = []

for file in DEPLOYMENT_FILES:

    print(
        f"Loading {file}..."
    )

    df = pd.read_parquet(file)

    deployment_parts.append(df)


deployment_df = pd.concat(
    deployment_parts,
    ignore_index=True
)


print(
    f"\nDeployment samples: {len(deployment_df)}"
)


# ============================================================
# REFERENCE PREDICTIONS
# ============================================================

print("\nCalculating reference statistics...")

reference_probabilities = model.predict_proba(
    X_reference
)[:, 1]

reference_predictions = (
    reference_probabilities >= 0.5
).astype(int)


# Reference confidence
reference_confidence = np.maximum(
    reference_probabilities,
    1 - reference_probabilities
)


# Binary entropy
reference_entropy = -(
    reference_probabilities
    * np.log2(
        np.clip(
            reference_probabilities,
            1e-12,
            1 - 1e-12
        )
    )
    +
    (1 - reference_probabilities)
    * np.log2(
        np.clip(
            1 - reference_probabilities,
            1e-12,
            1
        )
    )
)


reference_malware_pct = (
    reference_predictions.mean()
    * 100
)


reference_mean_confidence = (
    reference_confidence.mean()
)


reference_mean_entropy = (
    reference_entropy.mean()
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
# MONTHLY MONITORING
# ============================================================

results = []


deployment_df["date"] = pd.to_datetime(
    deployment_df["year_month"]
    if "year_month" in deployment_df.columns
    else deployment_df["timestamp"]
)


deployment_df["month"] = (
    deployment_df["date"]
    .dt.to_period("M")
    .astype(str)
)


for month, monthly_df in deployment_df.groupby(
    "month",
    sort=True
):

    print(
        f"\nProcessing {month}..."
    )


    X_month = monthly_df[
        feature_columns
    ]

    y_month = monthly_df["label"]


    # --------------------------------------------------------
    # MODEL PREDICTIONS
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        X_month
    )[:, 1]


    predictions = (
        probabilities >= 0.5
    ).astype(int)


    # --------------------------------------------------------
    # PERFORMANCE METRICS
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
    # CONFIDENCE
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
    # ENTROPY
    # --------------------------------------------------------

    entropy = -(
        probabilities
        * np.log2(
            np.clip(
                probabilities,
                1e-12,
                1 - 1e-12
            )
        )
        +
        (1 - probabilities)
        * np.log2(
            np.clip(
                1 - probabilities,
                1e-12,
                1
            )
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
    # PREDICTION DISTRIBUTION
    # --------------------------------------------------------

    predicted_malware_pct = (
        predictions.mean()
        * 100
    )


    prediction_shift_pct = abs(
        predicted_malware_pct
        - reference_malware_pct
    )


    # --------------------------------------------------------
    # FEATURE DRIFT
    # --------------------------------------------------------

    ks_values = []


    for feature in feature_columns:

        reference_values = (
            X_reference[feature]
            .values
        )

        monthly_values = (
            X_month[feature]
            .values
        )


        try:

            ks_stat, _ = ks_2samp(
                reference_values,
                monthly_values
            )

            ks_values.append(
                ks_stat
            )

        except Exception:

            ks_values.append(
                np.nan
            )


    ks_values = np.array(
        ks_values
    )


    mean_ks = np.nanmean(
        ks_values
    )


    median_ks = np.nanmedian(
        ks_values
    )


    significant_features_pct = (
        np.nanmean(
            ks_values > 0.05
        )
        * 100
    )


    # --------------------------------------------------------
    # SAVE MONTH
    # --------------------------------------------------------

    results.append(
        {
            "month": month,

            "samples": len(monthly_df),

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
        f"Samples={len(monthly_df)}, "
        f"Recall={recall:.4f}, "
        f"F1={f1:.4f}, "
        f"Confidence={mean_confidence:.4f}, "
        f"Entropy={mean_entropy:.4f}, "
        f"KS={mean_ks:.4f}, "
        f"Prediction shift={prediction_shift_pct:.2f}%"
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
    "LAMDA + LOGISTIC REGRESSION "
    "MONTHLY MONITORING COMPLETED"
)

print("=" * 70)


print("\nSaved to:")

print(
    OUTPUT_FILE
)


print("\nResults:")

print(
    results_df.to_string(
        index=False
    )
)