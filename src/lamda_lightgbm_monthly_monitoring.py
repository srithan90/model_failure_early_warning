"""
LAMDA + LightGBM Monthly Model-Health Monitoring

Frozen model:
    Trained on 2013 + 2014 + 2016

Reference:
    2016 test data

Deployment simulation:
    2017, 2018, 2019, 2023, 2024

Signals:
    - Confidence
    - Prediction entropy
    - Feature distribution drift (KS)
    - Prediction distribution shift

Performance:
    - Accuracy
    - Precision
    - Recall
    - F1
"""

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

RESULTS = Path("results")

MODEL_FILE = RESULTS / "lamda_lightgbm.pkl"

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

OUTPUT_FILE = (
    RESULTS /
    "lamda_lightgbm_monthly_monitoring.csv"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading frozen LAMDA LightGBM...")

model = joblib.load(
    MODEL_FILE
)


# ============================================================
# LOAD REFERENCE DATA
# ============================================================

print(
    "Loading LAMDA 2016 reference data..."
)

reference_df = pd.read_parquet(
    REFERENCE_FILE
)


# ============================================================
# FEATURE COLUMNS
# ============================================================

feature_columns = [
    col
    for col in reference_df.columns
    if col.startswith("feat_")
]


X_reference = reference_df[
    feature_columns
]

y_reference = reference_df["label"]


print(
    f"Reference samples: {len(X_reference)}"
)

print(
    f"Features: {len(feature_columns)}"
)


# ============================================================
# REFERENCE PREDICTIONS
# ============================================================

print(
    "\nCalculating reference statistics..."
)

reference_proba = model.predict_proba(
    X_reference
)[:, 1]


reference_pred = (
    reference_proba >= 0.5
).astype(int)


reference_confidence = np.maximum(
    reference_proba,
    1 - reference_proba
)


# ============================================================
# ENTROPY FUNCTION
# ============================================================

def calculate_entropy(probabilities):

    probabilities = np.clip(
        probabilities,
        1e-12,
        1 - 1e-12
    )

    return -(
        probabilities * np.log2(probabilities)
        +
        (1 - probabilities)
        * np.log2(1 - probabilities)
    )


reference_entropy = calculate_entropy(
    reference_proba
)


reference_malware_pct = (
    reference_pred.mean() * 100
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
# REFERENCE FEATURE DATA
# ============================================================

# Store reference feature arrays for KS testing.
reference_features = {
    column: X_reference[column].dropna().values
    for column in feature_columns
}


# ============================================================
# LOAD DEPLOYMENT DATA
# ============================================================

deployment_frames = []


for file in DEPLOYMENT_FILES:

    print(
        f"\nLoading deployment data: {file}"
    )

    df = pd.read_parquet(file)

    deployment_frames.append(
        df
    )


deployment_df = pd.concat(
    deployment_frames,
    ignore_index=True
)


# ============================================================
# DETERMINE MONTH COLUMN
# ============================================================

possible_date_columns = [
    "year_month",
    "month",
    "date",
    "timestamp",
    "datetime",
]


date_column = None


for column in possible_date_columns:

    if column in deployment_df.columns:

        date_column = column

        break


if date_column is None:

    raise ValueError(
        "No monthly date column found. "
        "Expected one of: "
        + ", ".join(possible_date_columns)
    )


deployment_df["date"] = pd.to_datetime(
    deployment_df[date_column],
    errors="coerce"
)


deployment_df = deployment_df.dropna(
    subset=["date"]
)


deployment_df["month"] = (
    deployment_df["date"]
    .dt.to_period("M")
    .astype(str)
)


# ============================================================
# MONTHLY MONITORING
# ============================================================

results = []


months = sorted(
    deployment_df["month"].unique()
)


for month in months:

    print(
        f"\nProcessing {month}..."
    )


    month_df = deployment_df[
        deployment_df["month"] == month
    ]


    X_month = month_df[
        feature_columns
    ]

    y_month = month_df["label"]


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

    entropy = calculate_entropy(
        probabilities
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
        predictions.mean()
        * 100
    )


    prediction_shift_pct = abs(
        predicted_malware_pct
        -
        reference_malware_pct
    )


    # --------------------------------------------------------
    # Feature drift
    # --------------------------------------------------------

    ks_values = []


    for column in feature_columns:

        reference_values = (
            reference_features[column]
        )

        current_values = (
            X_month[column]
            .dropna()
            .values
        )


        if (
            len(reference_values) == 0
            or len(current_values) == 0
        ):
            continue


        ks_stat, _ = ks_2samp(
            reference_values,
            current_values
        )


        ks_values.append(
            ks_stat
        )


    mean_ks = (
        np.mean(ks_values)
        if ks_values
        else np.nan
    )


    median_ks = (
        np.median(ks_values)
        if ks_values
        else np.nan
    )


    significant_features_pct = (
        np.mean(
            np.array(ks_values) > 0.05
        ) * 100
        if ks_values
        else np.nan
    )


    # --------------------------------------------------------
    # Save month
    # --------------------------------------------------------

    results.append(
        {
            "month": month,

            "samples": len(month_df),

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
        f"Samples={len(month_df)}, "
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


RESULTS.mkdir(
    parents=True,
    exist_ok=True
)


results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "LAMDA + LIGHTGBM MONTHLY MONITORING COMPLETED"
)

print(
    "=" * 70
)

print(
    "\nSaved to:"
)

print(
    OUTPUT_FILE
)

print(
    "\nResults:"
)

print(
    results_df.to_string(
        index=False
    )
)